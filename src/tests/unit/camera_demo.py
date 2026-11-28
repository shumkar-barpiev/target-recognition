import cv2

from src.hardware.camera_factory import create_camera_controller


def main():
    camera = create_camera_controller()

    try:
        camera.start()

        print("Camera started successfully")
        print("Press Q to exit")

        while True:
            frame = camera.read()

            if frame is None:
                print("Failed to capture frame")
                break

            cv2.imshow("Target Recognition - Camera Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
