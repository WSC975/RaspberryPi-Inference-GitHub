#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
树莓派一体化服务 (教学版，基于 pi.py)
端口：8888图像/5000模型/8080推理/9000HTTP控制

教学版相对原 pi.py 的新增：
  POST /shutdown   远程安全关机
  POST /reboot     远程重启
"""

import socket
import struct
import json
import os
import threading
import time
import logging
import subprocess
import urllib.parse
import queue
import numpy as np
import cv2
import tflite_runtime.interpreter as tflite
from http.server import HTTPServer, BaseHTTPRequestHandler

# 配置
HTTP_PORT = 9000
MODEL_RECEIVER_PORT = 5000
INFERENCE_PORT = 8080
PC_DATA_PORT = 8888
MODEL_SAVE_PATH = '/home/pie/Train_Result/cloud_track_mobilenetv2.tflite'
CAM_DEVICE = '/dev/video0'
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
TARGET_WIDTH = 96
TARGET_HEIGHT = 96
NUM_CLASSES = 3
CLASS_NAMES = ['alpha', 'beta', 'mu']

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局操作锁
capture_lock = threading.Lock()

# 拍照任务队列
shoot_queue = queue.Queue()
shoot_results = {}
shoot_counter = 0
shoot_lock = threading.Lock()


# ==================== 摄像头控制 ====================
class CameraController:
    def __init__(self):
        self.pc_data_ip = None
        self.camera_initialized = False

    def set_data_ip(self, ip):
        self.pc_data_ip = ip

    def _parse_mjpeg_stream(self, data):
        """从MJPEG流中解析出所有有效的JPEG帧"""
        frames = []
        i = 0
        while i < len(data) - 2:
            if data[i] == 0xFF and data[i+1] == 0xD8:
                start = i
                j = i + 2
                while j < len(data) - 1:
                    if data[j] == 0xFF and data[j+1] == 0xD9:
                        frame = data[start:j+2]
                        if len(frame) > 10000:
                            if frame[0:2] == b'\xff\xd8' and frame[-2:] == b'\xff\xd9':
                                frames.append(bytes(frame))
                        i = j + 2
                        break
                    j += 1
                else:
                    i += 1
            else:
                i += 1
        return frames

    def _estimate_clarity(self, img):
        """评估图像清晰度（亮度无关，与PC端camare.py一致）"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        normalized = cv2.equalizeHist(gray)
        denoised = cv2.GaussianBlur(normalized, (3, 3), 0.5)
        sx = cv2.Sobel(denoised, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(denoised, cv2.CV_64F, 0, 1, ksize=3)
        edge_score = np.mean(np.sqrt(sx ** 2 + sy ** 2))
        contrast_score = np.std(denoised.astype(np.float64))
        return edge_score * 0.6 + contrast_score * 0.4

    def _init_camera_once(self):
        if self.camera_initialized:
            return
        logger.info("初始化摄像头...")
        subprocess.run([
            '/usr/bin/v4l2-ctl', '--device', CAM_DEVICE,
            '--set-fmt-video', f'width={CAPTURE_WIDTH},height={CAPTURE_HEIGHT},pixelformat=MJPG'
        ], capture_output=True, timeout=2)
        controls = [
            ('focus_auto', '0'),
            ('focus_absolute', '50'),
            ('exposure_auto', '1'),
            ('exposure_absolute', '250'),
            ('white_balance_temperature_auto', '0'),
            ('white_balance_temperature', '4600'),
            ('sharpness', '80'),
            ('contrast', '90'),
            ('brightness', '135'),
            ('saturation', '90'),
            ('power_line_frequency', '1'),
        ]
        for ctrl, val in controls:
            try:
                subprocess.run([
                    '/usr/bin/v4l2-ctl', '--device', CAM_DEVICE,
                    '--set-ctrl', f'{ctrl}={val}'
                ], capture_output=True, timeout=1)
            except Exception:
                pass
        logger.info("预热摄像头（约5秒）...")
        for _ in range(8):
            self._quick_capture()
            time.sleep(0.6)
        self.camera_initialized = True
        logger.info("摄像头初始化完成")

    def _quick_capture(self):
        try:
            subprocess.run([
                '/usr/bin/v4l2-ctl', '--device', CAM_DEVICE,
                '--stream-mmap', '--stream-count', '2', '--stream-skip', '1', '--stream-to', '-'
            ], capture_output=True, timeout=3)
        except Exception:
            pass

    def capture_jpeg(self):
        """拍摄多帧，评估清晰度，返回最清晰的一帧JPEG"""
        with capture_lock:
            return self._capture_locked()

    def _capture_locked(self):
        """核心拍照逻辑：多帧采样 + 清晰度评估"""
        self._init_camera_once()
        best_jpeg = None
        best_score = -1.0

        for attempt in range(2):
            try:
                # 捕获12帧（跳过前3帧作为预热），覆盖一个AF搜索周期
                result = subprocess.run([
                    '/usr/bin/v4l2-ctl', '--device', CAM_DEVICE,
                    '--stream-mmap', '--stream-count=12', '--stream-skip=3', '--stream-to=-'
                ], capture_output=True, timeout=5)
                if result.stdout and len(result.stdout) > 10000:
                    frames = self._parse_mjpeg_stream(result.stdout)
                    if frames:
                        # 评估每帧清晰度，选最清晰的（不在图片上画任何文字）
                        for jpeg in frames:
                            try:
                                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                                if img is not None and img.size > 0:
                                    score = self._estimate_clarity(img)
                                    if score > best_score:
                                        best_score = score
                                        best_jpeg = jpeg
                            except Exception:
                                continue
                        if best_jpeg:
                            logger.info(f"拍照成功: 从{len(frames)}帧中选最清晰的 (score={best_score:.1f})")
                            break
                        else:
                            logger.warning(f"未能评估出有效清晰度，重试 {attempt+1}/2")
                    else:
                        logger.warning(f"未能解析出有效帧，重试 {attempt+1}/2")
                else:
                    logger.warning(f"拍照数据过小，重试 {attempt+1}/2")
            except subprocess.TimeoutExpired:
                logger.warning(f"拍照超时，重试 {attempt+1}/2")
            except Exception as e:
                logger.warning(f"v4l2 错误: {e}")
            time.sleep(0.3)

        # 回退到OpenCV方式（同样多帧选最优）
        if not best_jpeg:
            logger.warning("v4l2-ctl 拍照失败，尝试 OpenCV...")
            try:
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
                    for _ in range(5):
                        cap.read()
                    # 捕获8帧选最清晰的
                    best_frame = None
                    best_score = -1.0
                    for _ in range(8):
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            score = self._estimate_clarity(frame)
                            if score > best_score:
                                best_score = score
                                best_frame = frame
                    if best_frame is not None:
                        _, jd = cv2.imencode('.jpg', best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        best_jpeg = jd.tobytes()
                        logger.info(f"OpenCV拍照成功: 从8帧中选最清晰的 (score={best_score:.1f})")
                    cap.release()
            except Exception as e:
                logger.error(f"OpenCV 拍照失败: {e}")

        return best_jpeg

    def do_single_shot(self):
        with capture_lock:
            jpeg = self.capture_jpeg()
            if not jpeg:
                logger.error("未能获取有效图像")
                return False

            if not self.pc_data_ip:
                logger.error("未设置电脑 IP")
                return False

            for attempt in range(3):
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(10)
                    sock.connect((self.pc_data_ip, PC_DATA_PORT))
                    meta = {"source": "pi-camera", "format": "jpeg", "size": len(jpeg)}
                    meta_bytes = json.dumps(meta).encode('utf-8')
                    header = struct.pack(">II", len(meta_bytes), len(jpeg))
                    sock.sendall(header)
                    sock.sendall(meta_bytes)
                    sock.sendall(jpeg)
                    sock.close()
                    logger.info("拍照发送成功")
                    return True
                except Exception as e:
                    logger.warning(f"发送失败 {attempt+1}/3: {e}")
                    time.sleep(0.5)
            logger.error("发送失败")
            return False


# ==================== HTTP 控制服务器 ====================
def _delayed_system(cmd, delay=1.0):
    """延迟执行系统命令，给 HTTP 响应时间送达"""
    def _run():
        time.sleep(delay)
        os.system(cmd)
    threading.Thread(target=_run, daemon=True).start()


class ControlHandler(BaseHTTPRequestHandler):
    camera_controller = None

    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global shoot_counter
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == '/shoot':
            pc_ip = self.client_address[0]
            count = int(query.get('count', [1])[0])
            with shoot_lock:
                shoot_counter += 1
                task_id = shoot_counter
            shoot_queue.put({
                'task_id': task_id,
                'pc_ip': pc_ip,
                'count': count,
                'interval': 0,
                'camera_controller': self.server.camera_controller
            })
            self.send_json({
                "ok": True,
                "message": "shoot task queued",
                "task_id": task_id,
                "count": count
            })
        elif path == '/status':
            self.send_json({"ok": True, "service": "pi_server", "status": "READY"})
        elif path == '/health':
            self.send_json(self._build_health())
        elif path == '/test_shoot':
            try:
                jpeg = self.server.camera_controller.capture_jpeg()
                if jpeg and len(jpeg) > 5000:
                    self.send_json({"ok": True, "jpeg_size": len(jpeg)})
                else:
                    self.send_json({"ok": False, "error": "图像数据为空或过小",
                                    "jpeg_size": len(jpeg) if jpeg else 0}, 200)
            except Exception as e:
                self.send_json({"ok": False, "error": f"拍照异常: {e}"}, 200)
        else:
            self.send_json({"ok": False, "error": "not found"}, 404)

    def _build_health(self):
        info = {"ok": True, "service": "pi_server"}
        try:
            info["numpy_version"] = np.__version__
            info["numpy_ok"] = int(np.__version__.split(".")[0]) < 2
        except Exception as e:
            info["numpy_version"] = None
            info["numpy_ok"] = False
            info["numpy_error"] = str(e)
        srv = getattr(self.server, "inference_svc", None)
        info["tflite_loaded"] = bool(srv and srv.interpreter is not None)
        info["model_path"] = MODEL_SAVE_PATH
        info["model_exists"] = os.path.exists(MODEL_SAVE_PATH)
        if info["model_exists"]:
            try:
                info["model_size"] = os.path.getsize(MODEL_SAVE_PATH)
            except Exception:
                info["model_size"] = 0
        info["camera_device"] = CAM_DEVICE
        info["camera_exists"] = os.path.exists(CAM_DEVICE)
        info["all_ok"] = (
            info["numpy_ok"] and info["tflite_loaded"]
            and info["model_exists"] and info["camera_exists"]
        )
        if not info["all_ok"]:
            issues = []
            if not info["numpy_ok"]:
                issues.append(f"numpy 版本不兼容（当前 {info.get('numpy_version')}，需 <2）")
            if not info["model_exists"]:
                issues.append("TFLite 模型文件不存在")
            elif not info["tflite_loaded"]:
                issues.append("TFLite 模型加载失败（可能是 numpy 不兼容或文件损坏）")
            if not info["camera_exists"]:
                issues.append(f"摄像头未连接（{CAM_DEVICE} 不存在）")
            info["issues"] = issues
        return info

    def do_POST(self):
        """教学版新增：远程关机/重启"""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == '/shutdown':
            self.send_json({"ok": True, "message": "shutting down"})
            logger.info("收到关机请求，1 秒后执行 sudo shutdown -h now")
            _delayed_system("sudo shutdown -h now")
        elif path == '/reboot':
            self.send_json({"ok": True, "message": "rebooting"})
            logger.info("收到重启请求，1 秒后执行 sudo reboot")
            _delayed_system("sudo reboot")
        else:
            self.send_json({"ok": False, "error": "not found"}, 404)

    def log_message(self, format, *args):
        pass


# ==================== TFLite 推理服务 ====================
class InferenceServer:
    """使用 TensorFlow Lite 进行推理"""
    def __init__(self):
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.load_model()

    def load_model(self):
        if not os.path.exists(MODEL_SAVE_PATH):
            logger.warning(f"模型文件不存在: {MODEL_SAVE_PATH}")
            return
        try:
            self.interpreter = tflite.Interpreter(model_path=MODEL_SAVE_PATH)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            logger.info(f"TFLite 模型已加载: {MODEL_SAVE_PATH}")
            logger.info(f"输入形状: {self.input_details[0]['shape']}")
            logger.info(f"输出形状: {self.output_details[0]['shape']}")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self.interpreter = None

    def reload_model(self):
        self.load_model()

    def infer(self, img_array, generate_heatmap=False):
        if self.interpreter is None:
            return {
                'class': 'unknown',
                'class_id': -1,
                'confidence': 0.0,
                'probabilities': {name: 0.0 for name in CLASS_NAMES},
                'error': '模型未加载'
            }
        try:
            img_normalized = (img_array.astype(np.float32) / 127.5) - 1.0
            input_data = np.expand_dims(np.expand_dims(img_normalized, axis=0), axis=-1)
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            probs = output_data[0]
            pred = np.argmax(probs)
            result = {
                'class': CLASS_NAMES[pred],
                'class_id': int(pred),
                'confidence': float(probs[pred]),
                'probabilities': {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}
            }
            if generate_heatmap:
                result['heatmap'] = None
                result['heatmap_note'] = 'TFLite 模型不支持 Grad-CAM，请在 PC 端生成热力图'
            return result
        except Exception as e:
            logger.error(f"推理失败: {e}")
            return {
                'class': 'unknown',
                'class_id': -1,
                'confidence': 0.0,
                'probabilities': {name: 0.0 for name in CLASS_NAMES},
                'error': str(e)
            }


# ==================== 协议工具 ====================
def receive_packet(conn):
    header = conn.recv(8)
    if len(header) < 8:
        raise ConnectionError("连接断开")
    json_len, payload_len = struct.unpack('>II', header)
    json_data = b""
    while len(json_data) < json_len:
        chunk = conn.recv(min(4096, json_len - len(json_data)))
        if not chunk:
            raise ConnectionError("JSON数据接收中断")
        json_data += chunk
    meta = json.loads(json_data.decode('utf-8'))
    payload = b""
    while len(payload) < payload_len:
        chunk = conn.recv(min(4096, payload_len - len(payload)))
        if not chunk:
            raise ConnectionError("Payload接收中断")
        payload += chunk
    return meta, payload


def send_packet_simple(conn, data_dict):
    data = json.dumps(data_dict).encode('utf-8')
    conn.send(struct.pack(">II", len(data), 0))
    conn.send(data)


# ==================== 服务 ====================
def model_receiver_server(inference_srv):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', MODEL_RECEIVER_PORT))
    sock.listen(1)
    logger.info(f"模型接收端口 {MODEL_RECEIVER_PORT}")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    while True:
        conn, addr = sock.accept()
        conn.settimeout(300)
        try:
            logger.info(f"开始接收模型 from {addr}")
            meta, payload = receive_packet(conn)
            filename = meta.get("filename", "model.tflite")
            expected_size = meta.get("size", len(payload))
            logger.info(f"模型接收完成: {filename}, 大小: {len(payload)/1024/1024:.2f} MB")
            if len(payload) != expected_size:
                logger.warning(f"模型大小不匹配: 收到{len(payload)}字节, 期望{expected_size}字节")
            with open(MODEL_SAVE_PATH, 'wb') as f:
                f.write(payload)
            logger.info(f"模型已保存到: {MODEL_SAVE_PATH}")
            inference_srv.reload_model()
            send_packet_simple(conn, {"ok": True, "message": "Model received and reloaded",
                                      "filename": filename, "size": len(payload)})
            logger.info("模型已加载并准备就绪")
        except Exception as e:
            logger.error(f"模型接收失败: {e}")
            try:
                send_packet_simple(conn, {"ok": False, "error": str(e)})
            except Exception:
                pass
        finally:
            conn.close()


def inference_server(inference_srv):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(('0.0.0.0', INFERENCE_PORT))
    sock.listen(5)
    logger.info(f"推理端口 {INFERENCE_PORT}")
    while True:
        conn, addr = sock.accept()
        threading.Thread(target=handle_inference, args=(conn, inference_srv), daemon=True).start()


def handle_inference(conn, inference_srv):
    try:
        meta_len, img_len = struct.unpack(">II", conn.recv(8))
        meta_data = conn.recv(meta_len)
        meta = json.loads(meta_data.decode()) if meta_data else {}
        width = meta.get("width", TARGET_WIDTH)
        height = meta.get("height", TARGET_HEIGHT)
        img_data = b""
        while len(img_data) < img_len:
            chunk = conn.recv(img_len - len(img_data))
            if not chunk:
                break
            img_data += chunk
        img_array = np.frombuffer(img_data, dtype=np.uint8).reshape((height, width))
        generate_heatmap = meta.get("generate_heatmap", False)
        mode_str = "热力图" if generate_heatmap else "推理"
        result = inference_srv.infer(img_array, generate_heatmap=generate_heatmap)
        logger.info(f"{mode_str}结果: {result['class']} (置信度: {result['confidence']:.2f})")
        meta_out = {"ok": True, "source": "pi-inference"}
        meta_json = json.dumps(meta_out).encode('utf-8')
        result_json = json.dumps(result).encode('utf-8')
        header = struct.pack(">II", len(meta_json), len(result_json))
        conn.sendall(header)
        conn.sendall(meta_json)
        conn.sendall(result_json)
    except Exception as e:
        logger.error(f"推理处理错误: {e}")
        try:
            meta_out = {"ok": False, "error": str(e)}
            result = {"error": str(e)}
            meta_json = json.dumps(meta_out).encode('utf-8')
            result_json = json.dumps(result).encode('utf-8')
            header = struct.pack(">II", len(meta_json), len(result_json))
            conn.sendall(header)
            conn.sendall(meta_json)
            conn.sendall(result_json)
        except Exception:
            pass
    finally:
        conn.close()


def shoot_worker():
    logger.info("拍照工作线程已启动")
    while True:
        try:
            task = shoot_queue.get(timeout=1.0)
            if task is None:
                continue
            task_id = task['task_id']
            pc_ip = task['pc_ip']
            count = task['count']
            camera_controller = task['camera_controller']
            camera_controller.set_data_ip(pc_ip)
            logger.info(f"[任务{task_id}] 开始批量拍照: {count}张")
            results = []
            for i in range(count):
                success = camera_controller.do_single_shot()
                results.append({"index": i+1, "success": success})
                if i < count - 1:
                    time.sleep(0.5)
            with shoot_lock:
                shoot_results[task_id] = {
                    'results': results,
                    'all_success': all(r['success'] for r in results)
                }
            logger.info(f"[任务{task_id}] 完成: {sum(r['success'] for r in results)}/{count} 成功")
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"拍照工作线程错误: {e}")


def http_control_server(camera_ctrl, inference_svc):
    server = HTTPServer(('0.0.0.0', HTTP_PORT), ControlHandler)
    server.camera_controller = camera_ctrl
    server.inference_svc = inference_svc
    logger.info(f"HTTP控制端口 {HTTP_PORT}")
    server.serve_forever()


def main():
    logger.info("=" * 50)
    logger.info("树莓派服务启动 (教学版)")
    cam = CameraController()
    inference_svc = InferenceServer()
    threading.Thread(target=shoot_worker, daemon=True).start()
    threading.Thread(target=model_receiver_server, args=(inference_svc,), daemon=True).start()
    threading.Thread(target=inference_server, args=(inference_svc,), daemon=True).start()
    http_control_server(cam, inference_svc)


if __name__ == '__main__':
    main()