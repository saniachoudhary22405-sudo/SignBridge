import cv2
import time


def main():
    # Open the default webcam
    cap = cv2.VideoCapture(0)

    # Check whether the webcam opened successfully
    if not cap.isOpened():
        print("ERROR: Could not open the webcam.")
        print("Please check whether your camera is connected and available.")
        return

    print("Webcam started successfully.")
    print("Press 'q' to exit.")

    previous_time = time.perf_counter()

    while True:
        # Read one frame from the webcam
        ret, frame = cap.read()

        # Check whether frame capture was successful
        if not ret:
            print("ERROR: Failed to grab the frame.")
            break

        # Calculate FPS
        current_time = time.perf_counter()
        elapsed_time = current_time - previous_time

        if elapsed_time > 0:
            fps = 1 / elapsed_time
        else:
            fps = 0

        previous_time = current_time

        # Display FPS on the frame
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display the camera frame
        cv2.imshow("SignBridge - Webcam", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release the webcam
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print("Webcam stopped successfully.")


if __name__ == "__main__":
    main()