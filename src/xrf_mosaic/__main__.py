"""Development UI entry point: serve the mosaic builder on port 8765."""
from .ui import build_app


def main():
    build_app().run(host="0.0.0.0", port=8765, debug=False)


if __name__ == "__main__":
    main()
