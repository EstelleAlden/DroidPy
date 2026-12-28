# DroidPy

DroidPy is a native Android Python development environment. It combines a Kotlin and Jetpack Compose interface with an embedded ARM64 Termux-compatible environment for running Python, using packages, and working with files and shell tools.

## Core features

- **Python runtime:** Embedded Python environment with package-management integration.
- **Editor and Terminal:** Separate workspaces for writing code and running commands or scripts.
- **Files and projects:** Manage scripts and project files inside the app.
- **Crawler tools:** Built-in browser support for web navigation and data extraction workflows.
- **Native Android UI:** Built with Kotlin, Jetpack Compose, and Material 3.

## Platform

- Android 10 or later (API 29+).
- ARM64 (arm64-v8a) runtime and APK.
- Current embedded Python environment: Python 3.14.10.

## Project status

DroidPy is under active development. The Beta build is used for ongoing integration and testing; a Stable release has not been published.

GitHub Actions builds and validates the Android package. A successful CI run confirms only the checks performed by that workflow; it does not, by itself, establish physical-device verification.

## Documentation

- [Python package compatibility](docs/PACKAGE_COMPATIBILITY.md)
- [Native C++ and Rust project foundation](docs/architecture/NATIVE_CODE_PROJECTS.md)

## License

DroidPy's original project code is licensed under **GPL-3.0-only**. Third-party components retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
