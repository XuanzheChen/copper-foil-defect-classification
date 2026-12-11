"""Windows entry point for the GPU-preferred gold distribution."""

from api.api_server import main


if __name__ == "__main__":
    main(default_device="auto")
