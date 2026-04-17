from src.log_anomaly.config import get_settings
from src.log_anomaly.training import Trainer


def main() -> None:
    settings = get_settings()
    trainer = Trainer(settings)
    report = trainer.train_from_default_files()
    print(report)


if __name__ == "__main__":
    main()
