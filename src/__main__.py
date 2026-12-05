"""Start the CLI timer before loading application and model dependencies."""

from time import perf_counter


def run() -> None:
    started_at = perf_counter()
    from .main import main

    main(started_at=started_at)


if __name__ == "__main__":
    run()
