print('---------------------')

import mlflow

# The set_experiment API creates a new experiment if it doesn't exist.
mlflow.set_experiment("Deep Learning Experiment")

# IMPORTANT: Enable system metrics monitoring
mlflow.config.enable_system_metrics_logging()
mlflow.config.set_system_metrics_sampling_interval(1)


# Log epoch metrics
mlflow.log_metrics(
    {
        "train_loss": epoch_loss,
        "train_accuracy": epoch_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
    },
    step=epoch,
)
# Log checkpoint at the end of each epoch
mlflow.pytorch.log_model(model, name=f"checkpoint_{epoch}")

print(
    f"Epoch {epoch + 1}/{params['epochs']}, "
    f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%, "
    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
)

# Log the final trained model
model_info = mlflow.pytorch.log_model(model, name="final_model")

 