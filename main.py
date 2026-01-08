# -*- coding: utf-8 -*-
import cv2
import numpy as np
import threading
import queue
import time
import subprocess
import json
import base64
import websocket
import sys
import io

class StereoDistanceEstimator:
    def __init__(self, baseline=0.1, focal_length_px=800):
        self.baseline = baseline
        self.focal_length_px = focal_length_px
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16,
            blockSize=5,
            P1=8 * 5 * 5**2,
            P2=32 * 5 * 5**2,
            disp12MaxDiff=1,
            uniquenessRatio=3,
            speckleWindowSize=0,
            speckleRange=16
        )

    def estimate_distance(self, left_frame, right_frame):
        scale = 0.3
        left_small = cv2.resize(left_frame, None, fx=scale, fy=scale)
        right_small = cv2.resize(right_frame, None, fx=scale, fy=scale)

        gray_left = cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY)

        try:
            disparity = self.stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0
        except cv2.error as e:
            print(f"[ОШИБКА] Стереорасчёт не удался: {e}")
            return None

        disparity[disparity <= 0] = np.nan
        disparity[np.isinf(disparity)] = np.nan

        distance_map = (self.baseline * self.focal_length_px * scale) / disparity
        h, w = distance_map.shape
        center_roi = distance_map[h//3:2*h//3, w//3:2*w//3]
        valid_distances = center_roi[~np.isnan(center_roi)]

        return np.median(valid_distances) if len(valid_distances) > 0 else None



class CameraStream:
    def __init__(self, src, width=640, height=480, fps=5):
        self.src = src
        self.cap_lock = threading.Lock()

        self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                raise RuntimeError(f"[ОШИБКА] Камера {src} не открылась!")


        with self.cap_lock:
            actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"Камера {self.src}: реальное разрешение {actual_width}×{actual_height}")

            self.cap.set(cv2.CAP_PROP_FPS, fps)
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

            actual_fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            actual_codec = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
            if actual_codec != 'MJPG':
                print(f"[ПРЕДУПРЕЖДЕНИЕ] Камера {self.src}: не удалось установить MJPG (текущий: {actual_codec})")


        self.running = True
        self.q = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            try:
                with self.cap_lock:
                    ret, frame = self.cap.read()
                if ret:
                    if self.q.full():
                        try:
                            self.q.get_nowait()
                        except queue.Empty:
                            pass
                    self.q.put(frame)
                else:
                    print(f"[ПОПЫТКА ВОССТАНОВЛЕНИЯ] Камера {self.src} вернула False. Переоткрываем...")
                    with self.cap_lock:
                        self.cap.release()
                    time.sleep(1)

                    new_cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                    if new_cap.isOpened():
                        with self.cap_lock:
                            self.cap = new_cap
                        print(f"[УСПЕХ] Камера {self.src} переоткрыта.")
                    else:
                        new_cap = cv2.VideoCapture(self.src, cv2.CAP_V4L2)
                        if new_cap.isOpened():
                            with self.cap_lock:
                                self.cap = new_cap
                            print(f"[УСПЕХ] Камера {self.src} переоткрыта (V4L2).")
                        else:
                            print(f"[СБОЙ] Не удалось переоткрыть камеру {self.src}!")
                            self.running = False
                            break
            except Exception as e:
                print(f"[ОШИБКА] Исключение в потоке камеры {self.src}: {e}")
                time.sleep(3)

    def read(self, timeout=0.3):
        for _ in range(3):
            try:
                return self.q.get(timeout=timeout)
            except queue.Empty:
                continue
        return None

    def release(self):
        with self.cap_lock:
            self.running = False
            if self.cap.isOpened():
                self.cap.release()


def log_usb_status():
    try:
        result = subprocess.run(['lsusb'], capture_output=True, text=True, timeout=5)
        print(f"[USB] Состояние: {result.stdout.strip()}")
    except Exception as e:
        print(f"[ОШИБКА] Не удалось выполнить lsusb: {e}")

def check_usb_health():
    try:
        result = subprocess.run(['lsusb', '-t'], capture_output=True, text=True)
        print(f"[USB_TREE] {result.stdout}")
    except Exception as e:
        print(f"[ОШИБКА] Не удалось получить дерево USB: {e}")

# Глобальное подключение к WebSocket
ws = None

def connect_websocket():
    global ws
    try:
        ws = websocket.create_connection(
            "ws://192.168.0.105:8080/ws",
            timeout=10,
            header={
                "Origin": "http://192.168.0.105:8080",
                "Sec-WebSocket-Protocol": "v10.stomp, v11.stomp"
            }
        )
        print("[УСПЕХ] WebSocket подключено")

        connect_frame = (
            "CONNECT\n"
            "accept-version:1.2\n"
            "heart-beat:10000,10000\n"
            "\n\x00"
        )
        ws.send(connect_frame)

        response = ws.recv()
        if "CONNECTED" in response:
            print("[УСПЕХ] STOMP-подключение подтверждено")
            return True
        else:
            print(f"[ОШИБКА] Не получен CONNECTED: {response}")
            ws = None
            return False
    except websocket.WebSocketTimeoutException:
        print("[ОШИБКА] Таймаут при ожидании ответа сервера")
        ws = None
        return False

    except Exception as e:
        print(f"[ОШИБКА ПОДКЛЮЧЕНИЯ] {type(e).__name__}: {e}")
        ws = None
        return False

def send_stomp_frame(destination, data_dict, max_retries=3):
    global ws

    # Фильтруем None
    data_dict = {k: v for k, v in data_dict.items() if v is not None}

    # Проверяем destination
    if not destination.startswith('/') or ' ' in destination:
        print(f"[ОШИБКА] Некорректный destination: {destination}")
        return False

    for attempt in range(max_retries):
        if not ws or not ws.connected:
            if not connect_websocket():
                time.sleep(1.0)
                continue

        try:
            # Сериализация JSON и расчёт длины в байтах
            json_str = json.dumps(data_dict, ensure_ascii=False)
            content_bytes = json_str.encode('utf-8')
            content_length = len(content_bytes)

            # Лимит на размер
            if content_length > 40_000:  # 40 КБ
                print(f"[ПРЕДУПРЕЖДЕНИЕ] Сообщение слишком большое: {content_length} байт. Пропускаем.")
                return False

            # Сборка фрейма в байтах
            frame_bytes = (
                b"SEND\n" +
                f"destination:{destination}\n".encode('utf-8') +
                b"content-type:application/json\n" +
                f"content-length:{content_length}\n\n".encode('utf-8') +
                content_bytes +
                b'\x00'  # Нулевой байт-терминатор
            )

            print(f"[DEBUG] JSON_STR: {json_str}")
            print(f"[DEBUG] CONTENT_BYTES (первые 100): {content_bytes[:100]}")
            print(f"[DEBUG] CONTENT_LENGTH (байты): {content_length}")
            print(f"[DEBUG] FRAME_BYTES (первые 150): {frame_bytes[:150]}")


            ws.send(frame_bytes)
            print(f"[ОТПРАВЛЕНО] STOMP → {destination} (размер: {content_length} байт)")
            return True

        except websocket.WebSocketConnectionClosedException:
            print(f"[ПОПЫТКА {attempt + 1}/{max_retries}] WebSocket разорван. Переподключаемся...")
            ws = None
        except Exception as e:
            print(f"[ОШИБКА {attempt + 1}/{max_retries}] Отправка STOMP: {e}")

        time.sleep(1.0)  # Увеличенная пауза

    print(f"[СБОЙ] Не удалось отправить данные после {max_retries} попыток")
    return False

def main():
    # Настройка кодировки вывода
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    CAM_1, CAM_2 = 0, 2
    BASELINE, FOCAL_LENGTH = 0.1, 800

    try:
        estimator = StereoDistanceEstimator(BASELINE, FOCAL_LENGTH)
        cam1 = CameraStream(CAM_1, width=640, height=480, fps=5)
        cam2 = CameraStream(CAM_2, width=640, height=480, fps=5)
    except RuntimeError as e:
        print(f"[ФАТАЛЬНО] Ошибка инициализации: {e}")
        return

    time.sleep(2)

    print("Проверка камер...")
    for attempt in range(5):
        frames = [cam1.read(), cam2.read()]
        if all(f is not None for f in frames):
            print("Обе камеры работают. Запуск основного цикла.")
            break
        time.sleep(0.5)
    else:
        print("[ФАТАЛЬНО] Не удалось получить кадры от обеих камер!")
        return

    print("\nНажмите 'q' или ESC для выхода.")
    print("Расстояние отображается в метрах.\n")

    frame_count = 0
    start_time = time.time()
    skip_counter = 0

    # Подключаемся к WebSocket
    connect_websocket()

    try:
        while True:
            frame1 = cam1.read(timeout=0.3)
            frame2 = cam2.read(timeout=0.3)

            if frame1 is None or frame2 is None:
                jpg1_text = ""
                missing = [i for i, f in enumerate([frame1, frame2], 1) if f is None]
                skip_counter += 1
                print(f"[ПРЕДУПРЕЖДЕНИЕ] Нет кадров с камеры №{missing}. Пропуск итерации ({skip_counter}).")

                if skip_counter >= 5:
                    print("[ПРЕДУПРЕЖДЕНИЕ] Перегрузка USB. Пауза 2 сек для стабилизации.")
                    time.sleep(2)
                    skip_counter = 0
                continue
            else:
                skip_counter = max(skip_counter - 1, 0)

            # Оцениваем расстояние
            distance = estimator.estimate_distance(frame1, frame2)

            # Уменьшаем разрешение перед сжатием
            frame1_small = cv2.resize(frame1, (320, 240))
            frame2_small = cv2.resize(frame2, (320, 240))

            # Кодируем кадры в JPEG (качество 50) и Base64
            success1, buffer1 = cv2.imencode('.jpg', frame1_small, [cv2.IMWRITE_JPEG_QUALITY, 50])
            success2, buffer2 = cv2.imencode('.jpg', frame2_small, [cv2.IMWRITE_JPEG_QUALITY, 50])

            if not success1 or not success2:
                print("[ОШИБКА] Не удалось закодировать кадр в JPEG")
                jpg1_text = ""  # Гарантируем пустую строку при ошибке
            else:
                # Только если кодирование прошло успешно — кодируем в base64
                jpg1_text = base64.b64encode(buffer1).decode('ascii')
                jpg2_text = base64.b64encode(buffer2).decode('ascii')  # Не используется, но можно оставить


            # Отправляем кадр 1 (даже если пустой)
            #send_stomp_frame("/app/camera/video", {"imageBase64": jpg1_text})

            if success1:
                print(f"[ИНФО] Размер закодированного кадра: {len(buffer1)} байт")
            print(f"[ИНФО] Размер кадра после resize: {frame1_small.shape}")

            encode_errors = 0
            if not success1:
                encode_errors += 1
                print(f"[ОШИБКА # {encode_errors}] Кодирование кадра 1 не удалось")
            else:
                # Только если кодирование прошло успешно — кодируем в base64
                jpg1_text = base64.b64encode(buffer1).decode('ascii')
                jpg2_text = base64.b64encode(buffer2).decode('ascii')


                # Проверка длины Base64
                if len(jpg1_text) < 100:
                    print(f"[ПРЕДУПРЕЖДЕНИЕ] jpg1_text слишком короткий: {len(jpg1_text)} символов.")
                else:
                    print(f"[ИНФО] jpg1_text готов: {len(jpg1_text)} символов.")


            # Отправка imageBase64 (с проверкой)
            if jpg1_text and len(jpg1_text.strip()) > 0:
                send_stomp_frame("/app/camera/video", {"imageBase64": jpg1_text})
            else:
                print("[ОШИБКА] Не могу отправить imageBase64: jpg1_text пуст.")


            # Отправка CameraData (с проверкой frame1)
            if distance is not None:
                if not jpg1_text or len(jpg1_text.strip()) == 0:
                    print("[ОШИБКА] jpg1_text пуст! CameraData не отправлен.")
                    continue

                distance_data = {
                    "distance": float(distance),
                    "timestamp": time.time(),
                    "frame1": jpg1_text
                }
                send_stomp_frame("/app/camera/data", distance_data)

            # Визуализация
            combined = cv2.hconcat([frame1, frame2])
            combined = cv2.resize(combined, (640, 240))
            text = f'Distance: {distance:.2f} m' if distance is not None else 'Distance: N/A'
            cv2.putText(combined, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Стерео-система (2 камеры)", combined)

            key = cv2.waitKey(1000) & 0xFF
            if key == ord('q') or key == 27:
                print("Завершение по запросу пользователя.")
                break

            frame_count += 1

            if frame_count % 200 == 0:
                log_usb_status()
            if frame_count % 600 == 0:
                check_usb_health()

            if time.time() - start_time >= 5.0:
                fps = frame_count / (time.time() - start_time)
                print(f"FPS: {fps:.1f} (за 5 сек), пропуски: {skip_counter}")
                frame_count, start_time = 0, time.time()

    except KeyboardInterrupt:
        print("\n[ПРЕДУПРЕЖДЕНИЕ] Прервано пользователем (Ctrl+C).")
    except Exception as e:
        print(f"\n[ОШИБКА] Непредвиденная ошибка: {e}")
    finally:
        print("Освобождение ресурсов...")
        if ws and ws.connected:
            try:
                ws.close()
            except:
                pass
        cam1.release()
        cam2.release()
        cv2.destroyAllWindows()
        print("Работа завершена.")

if __name__ == '__main__':
    main()
