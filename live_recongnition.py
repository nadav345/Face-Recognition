import cv2
import numpy as np
import pickle
from recognize import get_weights, identify_person

def align_face(img, left_eye, right_eye):
    '''
    Takes an image frame and aligns it so the eyes are horizontal, and scale matches that of database
    '''
    # Target eye positions in the final 92x112 image
    # Take coordinates that are standard for the AT&T database style
    DESIRED_LEFT_EYE = (0.3, 0.35) 
    DESIRED_WIDTH = 92
    DESIRED_HEIGHT = 112

    # Calculate the angle of the eyes
    dY = right_eye[1] - left_eye[1]
    dX = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dY, dX))

    # Calculate the scale
    # Set the eyes to be exactly (1.0 - 2*0.3) = 40% of the width apart
    desired_eye_dist = DESIRED_WIDTH * (1.0 - 2 * DESIRED_LEFT_EYE[0])
    actual_eye_dist = np.sqrt(dX**2 + dY**2)
    scale = desired_eye_dist / actual_eye_dist

    # Calculate the center point between eyes
    eyes_center = ( (left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2 )

    # Get the Rotation Matrix
    # This matrix handles both the rotation around the eyes and the zoom
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)

    # Adjust the matrix to center the eyes at DESIRED coordinates
    tX = DESIRED_WIDTH * 0.5
    tY = DESIRED_HEIGHT * DESIRED_LEFT_EYE[1]
    M[0, 2] += (tX - eyes_center[0])
    M[1, 2] += (tY - eyes_center[1])

    # Apply the transformation (The "Affine" Warp)
    aligned_face = cv2.warpAffine(img, M, (DESIRED_WIDTH, DESIRED_HEIGHT))
    
    return aligned_face

def main():
    '''
    Connects to camera, uses Haar Cascade by OpenCV to detect face, load face and use the recognition brain in 'recognize.py'
    '''
    # Load model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)

    # Load detectors
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    cap = cv2.VideoCapture(0)  # Connect to camera

    while True:
        # Check if getting input and retrieve frames
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # Change frame to grayscale
        
        # Find the face area to focus the eye search
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)

            # Only proceed if there are exactly 2 eyes for alignment
            if len(eyes) == 2:
                # Sort eyes left-to-right
                eyes = sorted(eyes, key=lambda e: e[0])
                # Coordinates relative to the full frame
                left_eye = (x + eyes[0][0] + eyes[0][2]/2, y + eyes[0][1] + eyes[0][3]/2)
                right_eye = (x + eyes[1][0] + eyes[1][2]/2, y + eyes[1][1] + eyes[1][3]/2)

                # Align face for recognition script
                aligned_face = align_face(gray, left_eye, right_eye)
                
                # Get coordinate vector for this frame
                w_test = get_weights(aligned_face / 255.0, model)
                # Identify the person
                name, distance = identify_person(w_test, model)

                # Set color based on confidence - red for Unkown, green for possible match
                color = (0, 255, 0) if distance < 30 else (0, 0, 255)
                label = f"{name} ({distance:.1f})" if distance < 30 else "Unknown"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow('Live Eigenface Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()