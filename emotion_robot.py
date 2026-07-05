"""
智能机器人情感交互系统
模块化架构：摄像头采集 → 人脸检测 → 情绪识别 → 对话生成
"""
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import requests
import json
import time


# ============ 配置 ============
MODEL_PATH = "emotion_model.h5"
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
EMOTION_CN = {
    'angry': '生气', 'disgust': '厌恶', 'fear': '恐惧',
    'happy': '开心', 'sad': '悲伤', 'surprise': '惊讶', 'neutral': '平静'
}
# 大模型API配置（示例，使用时替换为真实API）
LLM_API_URL = "https://api.example.com/chat"
LLM_API_KEY = "your-api-key"
IMG_SIZE = 48


class FaceDetector:
    """人脸检测模块"""
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def detect(self, frame):
        """检测人脸，返回裁剪后的人脸区域"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        results = []
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            results.append({
                'bbox': (x, y, w, h),
                'face': face_resized,
                'frame': frame[y:y+h, x:x+w]
            })
        return results


class EmotionRecognizer:
    """情绪识别模块"""
    def __init__(self, model_path=MODEL_PATH):
        self.model = load_model(model_path)
        self.current_emotion = "neutral"
        self.emotion_history = []

    def predict(self, face_img):
        """预测单张人脸的情绪"""
        img = face_img.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0
        pred = self.model.predict(img, verbose=0)[0]
        emotion_idx = np.argmax(pred)
        confidence = pred[emotion_idx]
        emotion = EMOTIONS[emotion_idx]
        self.current_emotion = emotion
        self.emotion_history.append(emotion)
        if len(self.emotion_history) > 30:
            self.emotion_history.pop(0)
        return emotion, confidence

    def get_dominant_emotion(self):
        """获取最近30帧的主导情绪"""
        if not self.emotion_history:
            return "neutral"
        from collections import Counter
        return Counter(self.emotion_history).most_common(1)[0][0]


class DialogueManager:
    """对话管理模块（含降级方案）"""
    EMOTION_RESPONSES = {
        'happy': [
            "你看起来心情不错！有什么开心的事吗？",
            "笑容是最好的语言！今天是什么好日子？"
        ],
        'sad': [
            "我注意到你好像有些难过，需要聊聊吗？",
            "每个人都会有低落的时候，我在这里陪着你。"
        ],
        'angry': [
            "深呼吸，放松一下。有什么我可以帮你的吗？",
            "我理解你现在很生气，要不要先冷静一下？"
        ],
        'surprise': [
            "你看起来很惊讶！发生了什么有趣的事？",
            "哇，是什么让你这么意外？"
        ],
        'fear': [
            "别担心，我在这里。能和我说说你在害怕什么吗？",
            "恐惧是人之常情，试着告诉我发生了什么。"
        ],
        'disgust': [
            "你好像对什么感到不满，愿意聊聊吗？",
            "遇到什么让人不愉快的事了吗？"
        ],
        'neutral': [
            "今天过得怎么样？",
            "有什么我可以帮你的吗？",
            "我在听，请随时和我说。"
        ]
    }

    def generate_response(self, emotion):
        """关键词匹配降级方案（大模型不可用时自动切换）"""
        cn_emotion = EMOTION_CN.get(emotion, "平静")
        templates = self.EMOTION_RESPONSES.get(emotion, self.EMOTION_RESPONSES['neutral'])
        response = np.random.choice(templates)
        return f"[{cn_emotion}] {response}"

    def generate_llm_response(self, emotion, user_input=None):
        """调用大模型API生成情感化回复"""
        try:
            cn_emotion = EMOTION_CN.get(emotion, "平静")
            prompt = f"用户当前情绪是{cn_emotion}。请用温暖、人性化的语气回复，回复要简短（50字以内）。"
            if user_input:
                prompt = f"用户说：'{user_input}'。用户情绪是{cn_emotion}。请回复。"

            resp = requests.post(
                LLM_API_URL,
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                json={"prompt": prompt, "max_tokens": 100},
                timeout=5
            )
            if resp.status_code == 200:
                return resp.json().get("response", self.generate_response(emotion))
        except Exception as e:
            print(f"大模型API调用失败，使用降级方案: {e}")
        return self.generate_response(emotion)


class EmotionRobot:
    """主控制器"""
    def __init__(self):
        self.detector = FaceDetector()
        self.recognizer = EmotionRecognizer()
        self.dialogue = DialogueManager()
        self.use_llm = False  # 设为True启用大模型
        self.fps = 0
        self.frame_count = 0
        self.last_time = time.time()

    def process_frame(self, frame):
        """处理单帧：检测 → 识别 → 生成回复"""
        self.frame_count += 1

        # FPS计算
        if self.frame_count % 30 == 0:
            elapsed = time.time() - self.last_time
            self.fps = 30 / elapsed
            self.last_time = time.time()

        # 人脸检测
        faces = self.detector.detect(frame)

        results = []
        for face_data in faces:
            x, y, w, h = face_data['bbox']

            # 情绪识别
            emotion, confidence = self.recognizer.predict(face_data['face'])

            # 对话生成
            if self.use_llm:
                reply = self.dialogue.generate_llm_response(emotion)
            else:
                reply = self.dialogue.generate_response(emotion)

            # 绘制结果
            color = (0, 255, 0) if emotion == 'happy' else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f"{EMOTION_CN.get(emotion, emotion)} ({confidence:.2f})"
            cv2.putText(frame, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, reply[:30], (x, y+h+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            results.append({
                'bbox': (x, y, w, h),
                'emotion': emotion,
                'confidence': confidence,
                'reply': reply
            })

        # 显示FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return frame, results

    def run(self):
        """启动实时摄像头交互"""
        cap = cv2.VideoCapture(0)
        print("🤖 智能机器人情感交互系统已启动！")
        print("按 'q' 退出, 按 'l' 切换大模型模式")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame, results = self.process_frame(frame)

            # 如果检测到人脸，打印对话
            for r in results:
                if r['confidence'] > 0.6:
                    print(f"[{EMOTION_CN[r['emotion']]}] {r['reply']}")

            cv2.imshow('Emotion Robot', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                self.use_llm = not self.use_llm
                print(f"大模型模式: {'开启' if self.use_llm else '关闭（降级方案）'}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    robot = EmotionRobot()
    robot.run()
