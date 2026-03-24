import cv2
from pathlib import Path
from live_recongnition import align_face

def capture_user_face(data_path='data', name='New_User'):
    '''
    This function connects to the user's camera and detects their face
    With a key press, it saves images in the same format as the database to store them as a new person
    In order to use the images later in recognition, make sure to run 'load_faces.py' again
    '''
    # Initialize the webcam
    cap = cv2.VideoCapture(0)
    
    # Load the eye detector (Haar Cascade)
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    # Wait for getting 10 images
    count = 0
    print(f"Align your face. Press 's' to capture image {count+1}/10")

    while count < 10:
        # Check if getting input and retrieve frames
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # Change frame to grayscale
        
        # Detect eyes in the full frame 
        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Draw a preview to confirm it sees your eyes
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            
        cv2.imshow('Face Enrollment', frame)  # Display frames
        
        key = cv2.waitKey(1) & 0xFF  # Retrieve key presses
        
        # Press 's' to save a frame
        if key == ord('s') and len(eyes) >= 2:
            # Sort eyes left-to-right
            eyes = sorted(eyes, key=lambda e: e[0])
            left_eye = (eyes[0][0] + eyes[0][2]//2, eyes[0][1] + eyes[0][3]//2)
            right_eye = (eyes[1][0] + eyes[1][2]//2, eyes[1][1] + eyes[1][3]//2)
            
            # Use the align_face function to create a pgm to the database in the same format
            processed_face = align_face(gray, left_eye, right_eye)
            
            # Save the file in data folder
            save_path = f"{data_path}/{name}/{count+1}.pgm"
            folder_path = f"{data_path}/{name}"
            Path(folder_path).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_path, processed_face)
            
            count += 1
            print(f"Captured {count}/10...")
            print(f'saved to {save_path}')

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_user_face()