echo "Configuring Accelerate..."
accelerate config

echo "Launching Training"
accelerate launch train_model.py