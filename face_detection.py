import cv2 
from deepface import DeepFace   

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0) 
frame_count = 0
emotion = "detecting..."
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    frame_count += 1

    for (x, y, w, h) in faces:             

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        face_img = frame[y:y+h, x:x+w]     #cuts out only the face from the frame
        
        if frame_count % 10 == 0:          # analyzes the emotion every 10 frames to reduce processing load
            try:
                face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                result = DeepFace.analyze(face_img_rgb, actions=['emotion'], enforce_detection=False)
               
                if isinstance(result,list):
                    emotion = result[0]['dominant_emotion']

                else:
                    emotion = result['dominant_emotion']
            except Exception as e:
                print(e)
                emotion = "Error"
        
        cv2.putText(frame, f'Emotion: {emotion}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    cv2.imshow('Face Detection', frame)

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
