import cv2
import os

def main():
    # --- Step 1: Set file paths ---
    current_dir = os.getcwd()
    face_cascade_path = os.path.join(current_dir, "haarcascade_frontalface_default.xml")
    smile_cascade_path = os.path.join(current_dir, "haarcascade_smile.xml")
    image_path = os.path.join(current_dir, "test_image.jpg")

    # --- Step 2: Load Haar Cascades ---
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    smile_cascade = cv2.CascadeClassifier(smile_cascade_path)

    if face_cascade.empty() or smile_cascade.empty():
        print("❌ Error: Could not load Haar cascade files. Check filenames and paths.")
        return

    # --- Step 3: Load the test image ---
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Error: Could not load image. Make sure 'test_image.jpg' exists.")
        return

    # --- Step 4: Convert to grayscale ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Step 5: Detect faces ---
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    print(f"🧑 Detected {len(faces)} face(s).")

    # --- Step 6: Detect smiles within each face ---
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]

        smiles = smile_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.7,
            minNeighbors=22,
            minSize=(25, 25)
        )

        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)

    # --- Step 7: Display and save output ---
    cv2.imshow("Smile Detection", img)
    cv2.imwrite(os.path.join(current_dir, "output.jpg"), img)

    print("✅ Smile detection complete.")
    print("📁 Output saved as 'output.jpg'.")
    print("🔒 Press any key in the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
