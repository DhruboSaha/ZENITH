"""Unmodified training function from the author's reference experiments.

An independent oracle for checking packaged optimizers. All seven supplied
SGD/Adam/Adagrad/RMSprop reference notebooks use this exact function. Kept as a
small test fixture so tests do not require experiment notebooks or datasets.
"""

import time
from collections import deque
import torch

log_data = []
batch_log_data = []

def train_model_adaptive(model, train_loader, val_loader, criterion, optimizer, device, epochs=10, initial_lr=0.1, window_size=5000):

    global log_data
    log_data.clear()

    global batch_log_data
    batch_log_data.clear()

    model.to(device)
    best_val_acc = 0.0
    start_time = time.time()

    # Initialize state variables
    lr_window = deque(maxlen=window_size)
    lr_window_sum = 0.0
    lr_max_so_far = 0.0
    # REMOVED: Patience variables
    lr_current = initial_lr

    # OPTIMIZATION: Track what is currently on the optimizer to avoid lookup overhead
    applied_lr = initial_lr

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        # OPTIMIZATION: Replaced list with a simple float accumulator
        epoch_l2_sum = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()

            # Calculate L2 norm efficiently (returns float)
            val_l2 = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf')).item()

            optimizer.step()

# ==== START OF NEW CODE ====
            # 1. Metrics & Sync
            current_loss = loss.item()

            # Calculate batch accuracy
            _, batch_predicted = outputs.max(1)
            batch_correct = batch_predicted.eq(targets).sum().item()
            batch_size = targets.size(0)
            batch_acc = 100. * batch_correct / batch_size

            # 2. Get L2 Norm (Already calculated above as val_l2)

            # OPTIMIZATION: Add to running sum
            epoch_l2_sum += val_l2

            # Adaptive Learning Rate Logic
            if len(lr_window) == window_size:
                lr_window_sum -= lr_window[0]

            lr_window.append(val_l2)
            lr_window_sum += val_l2

            # --- SIMPLIFIED LOGIC (No Patience) ---
            if len(lr_window) == window_size:
                rolling_mean = lr_window_sum / float(window_size)
                lr_max_so_far = max(lr_max_so_far, rolling_mean)

                # Direct update: No patience check needed
                if lr_max_so_far > 1e-8:
                    ideal_lr = initial_lr * (rolling_mean / lr_max_so_far) ** 1.0
                else:
                    ideal_lr = initial_lr

                lr_current = ideal_lr

            # -----------------------------------------
            # Apply LR immediately
            # OPTIMIZATION: Check local variable instead of accessing optimizer object properties
            if applied_lr != lr_current:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_current
                applied_lr = lr_current

            # 3. Log
            batch_log_data.append({
                'Epoch': epoch + 1,
                'Batch': batch_idx + 1,
                'Global Step': (epoch * len(train_loader)) + batch_idx,
                'Batch Loss': current_loss,
                'Batch Acc': batch_acc,
                'L2 Norm': val_l2,
                'LR': applied_lr
            })
# ==== END OF NEW CODE ====

            running_loss += current_loss * batch_size
            correct += batch_correct
            total += batch_size

        train_loss = running_loss / total
        train_acc = 100. * correct / total

        # Validation phase
        val_start_time = time.time() # <--- ADD THIS LINE
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        val_loss /= val_total
        val_acc = 100. * val_correct / val_total

        val_elapsed = time.time() - val_start_time # <--- ADD THIS LINE

        # OPTIMIZATION: Calculate average from running sum
        grad_norm_l2 = epoch_l2_sum / len(train_loader)

        elapsed = time.time() - start_time

        marker = "✅" if val_acc > best_val_acc else ""
        print(f"{marker} Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.7f}, Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.7f}, Acc: {val_acc:.2f}% | "
              f"L2: {grad_norm_l2:.4e}| "
              f"LRate: {applied_lr:.3f} | "
              f"Val Time: {val_elapsed:.2f}s | " # <--- ADD THIS LINE
              f"Time Elapsed: {elapsed:.2f}s")

        log_data.append({
            'Epoch': epoch + 1,
            'Train Loss': train_loss,
            'Train Accuracy (%)': train_acc,
            'Validation Loss': val_loss,
            'Validation Accuracy (%)': val_acc,
            'L2 Norm': grad_norm_l2,
            'Validation Time (s)': val_elapsed, # <--- ADD THIS LINE
            'Time Elapsed (s)': elapsed,
            'LR': applied_lr
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
