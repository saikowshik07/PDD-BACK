# ==============================================================================
# SignVision AI — Deep Learning Gesture Inference Service
# Python OpenCV + MediaPipe + Keras/TensorFlow LSTM Pipeline
# ==============================================================================

import cv2
import numpy as np
import os
import time
import json
try:
    import mediapipe as mp
    import tensorflow as tf
except ImportError:
    print("[WARNING] mediaPipe or tensorflow is not installed. Running in architectural blueprint mode.")

class SignVisionInference:
    def __init__(self, model_path="models/signvision_lstm.h5"):
        self.model_path = model_path
        
        # 1. Initialize MediaPipe holistic and hands detection
        try:
            self.mp_holistic = mp.solutions.holistic
            self.mp_drawing = mp.solutions.drawing_utils
            self.holistic = self.mp_holistic.Holistic(
                min_detection_confidence=0.5, 
                min_tracking_confidence=0.5
            )
        except NameError:
            self.holistic = None
            print("[INFO] MediaPipe class stubbed.")

        # 2. Load trained Keras model
        self.actions = np.array(['Hello', 'Thank You', 'Help', 'Yes', 'No', 'Emergency', 'Food', 'Water'])
        try:
            self.model = tf.keras.models.load_model(model_path)
            print(f"[SUCCESS] Loaded weights from {model_path}")
        except Exception as e:
            self.model = None
            print(f"[INFO] Model weights path '{model_path}' not loaded. Initializing structural simulation.")

    def extract_keypoints(self, results):
        """
        Extract coordinates from MediaPipe results and flatten them into a single feature vector.
        Each hand has 21 keypoints. Each keypoint has X, Y, Z.
        Vector: Face landmarks (468*3), Pose (33*4), Left Hand (21*3), Right Hand (21*3).
        """
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        
        return np.concatenate([pose, face, lh, rh])

    def mediapipe_detection(self, image, model):
        """Processes OpenCV BGR image and extracts landmarks using MediaPipe."""
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Color conversion BGR -> RGB
        image.flags.writeable = False                  # Image is no longer writeable
        results = model.process(image)                 # Make prediction
        image.flags.writeable = True                   # Image is writeable 
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Color conversion RGB -> BGR
        return image, results

    def draw_styled_landmarks(self, image, results):
        """Draws skeleton connection lines onto the live camera image frame."""
        if not self.holistic:
            return
        
        # Draw face connections
        self.mp_drawing.draw_landmarks(image, results.face_landmarks, self.mp_holistic.FACEMESH_CONTOURS, 
                                 self.mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                                 self.mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)) 
        # Draw pose connections
        self.mp_drawing.draw_landmarks(image, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS,
                                 self.mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
                                 self.mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)) 
        # Draw left hand connections
        self.mp_drawing.draw_landmarks(image, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS, 
                                 self.mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                                 self.mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)) 
        # Draw right hand connections  
        self.mp_drawing.draw_landmarks(image, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS, 
                                 self.mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                                 self.mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)) 

    def run_live_inference(self):
        """
        Runs the webcam inference loop.
        Captures video frame, tracks coordinates, constructs a temporal sequence of 30 frames,
        and feeds it into the LSTM model for classification.
        """
        sequence = []
        sentence = []
        predictions = []
        threshold = 0.7  # Confidence classification limit
        
        cap = cv2.VideoCapture(0)
        
        # Check webcam connection
        if not cap.isOpened():
            print("[ERROR] Could not connect to VideoSource index (0)")
            return

        print("[INFO] Camera stream opened. Press 'q' to exit inference loop.")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Perform MediaPipe Landmark detection
            if self.holistic:
                image, results = self.mediapipe_detection(frame, self.holistic)
                
                # Draw styled overlay onto image
                self.draw_styled_landmarks(image, results)
                
                # Extract coordinates
                keypoints = self.extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-30:] # Maintain buffer size of 30 frames
                
                # Run LSTM classifier once sequence buffer is full
                if len(sequence) == 30 and self.model:
                    res = self.model.predict(np.expand_dims(sequence, axis=0))[0]
                    prediction_idx = np.argmax(res)
                    confidence = res[prediction_idx]
                    
                    # Log raw predictions
                    predictions.append(prediction_idx)
                    
                    # Stable prediction check
                    if np.unique(predictions[-10:])[0] == prediction_idx:
                        if confidence > threshold:
                            predicted_gesture = self.actions[prediction_idx]
                            
                            if len(sentence) > 0:
                                if predicted_gesture != sentence[-1]:
                                    sentence.append(predicted_gesture)
                            else:
                                sentence.append(predicted_gesture)
                                
                            # Overlay recognized text details on cv2 frame
                            cv2.putText(image, f"Gesture: {predicted_gesture} ({confidence * 100:.1f}%)", 
                                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 240, 255), 2, cv2.LINE_AA)
                            
                    # Slice sentences log
                    if len(sentence) > 5:
                        sentence = sentence[-5:]
            else:
                image = frame
                cv2.putText(image, "MediaPipe Blueprint Mode - OpenCV Frame active", (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            
            # Show cv2 application display frame
            cv2.imshow('SignVision AI — Camera Detection Stream', image)
            
            # Break loop key handler
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = SignVisionInference()
    # To run local execution, execute: `python ai_service.py`
    # For architecting, we demonstrate capture loop structure.
    print("[INFO] Initialized SignVision Inference Module.")
