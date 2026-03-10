try:
    from .service.experiments import run_training_pipeline
except ImportError:
    from service.experiments import run_training_pipeline


def main():
    run_training_pipeline()


if __name__ == "__main__":
    main()
