from dynamics_model import DynamicsModel
from aquacropGymEnv.aquacrop_env import AquaCropEnv, south_carolina_cotton_config
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
import datetime
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split


def step_dynamic(orig_env, model, state, action, dap):
    irr_depth = 0.0
    if orig_env.action_set in ['depth_discreet']:
        depth = orig_env.action_depths[int(action)]

        irr_depth = depth

    # if making binary yes/no irrigation decisions

    elif orig_env.action_set in ['binary']:
        if action == 1:
            depth = orig_env.max_irr  # apply max irr
        else:
            depth = 0

        irr_depth = depth

    # if specifying depth from continuous range

    elif orig_env.action_set in ['depth']:
        depth = np.clip(action[0] * orig_env.max_irr, 0, orig_env.max_irr)
        irr_depth = depth

    ref_day = datetime.datetime(year=orig_env.simcalyear, month=orig_env.month, day=orig_env.day) # this is time_step_counter 0 and dap 1
    date_after = ref_day + datetime.timedelta(days=dap)
    future_day = date_after + datetime.timedelta(days=orig_env.days_to_irr)

    weather_data = orig_env.model.weather_df[(orig_env.model.weather_df['Date'] >= date_after) & (orig_env.model.weather_df['Date'] <= future_day)]
    weather_obs = weather_data.values[:, 2:4]
    weather_obs = np.array(weather_obs, dtype=np.float32)

    input_state = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0)
    input_weather = torch.from_numpy(weather_obs).unsqueeze(0)
    action = torch.tensor([[irr_depth]], dtype=torch.float32)
    out_state, out_done, out_reward, _ = model(input_state, input_weather, action)
    next_state = out_state.detach().cpu().squeeze(0).numpy()
    reward = out_reward.item()
    done = out_done.item() > 0.5
    return next_state, reward, done


# def train_dynamics_model(model, train_buffer, epochs=10):
#     train_batch_size = 512
#     optimizer = torch.optim.Adam(lr=5e-4, weight_decay=1e-6, params=model.parameters())
#     for _ in range(epochs):
#         sample = train_buffer.sample_with_external(train_batch_size)
#
#         out_states, out_dones, out_reward, _ = model(sample['state'], sample['ext_obs'], sample['action'].unsqueeze(1))
#
#         loss1 = torch.nn.L1Loss()(out_states, sample['next_state'])
#         loss2 = torch.nn.MSELoss()(out_dones, sample['done'].float().unsqueeze(1))
#         loss3 = torch.nn.MSELoss()(out_reward, sample['reward'].float().unsqueeze(1))
#
#         loss = loss1 + loss2 + loss3
#
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()


def train_dynamics_model(model, train_buffer, epochs=100, patience=5, best_model_path='best_model.pth'):
    train_batch_size = 512
    optimizer = torch.optim.Adam(lr=1e-3, weight_decay=1e-6, params=model.parameters())
    data_len = train_buffer.length
    # Create a TensorDataset from the train_buffer
    dataset = TensorDataset(
        train_buffer.states[:data_len],
        train_buffer.ext_obs[:data_len],
        train_buffer.actions[:data_len],
        train_buffer.next_states[:data_len],
        train_buffer.dones[:data_len],
        train_buffer.rewards[:data_len]
    )

    # Split the dataset into training and validation sets.
    dataset_size = len(dataset)
    val_size = int(0.2 * dataset_size)
    train_size = dataset_size - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Create DataLoaders for training and validation
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_batch_size, shuffle=False)

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    # training
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for batch in train_loader:
            state, ext_obs, action, next_state, done, reward = batch

            out_states, out_dones, out_reward, _ = model(state, ext_obs, action.unsqueeze(1))

            loss1 = torch.nn.L1Loss()(out_states, next_state)
            loss2 = torch.nn.MSELoss()(out_dones, done.float().unsqueeze(1))
            loss3 = torch.nn.MSELoss()(out_reward, reward.float().unsqueeze(1))
            loss = loss1 + loss2 + loss3

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                state, ext_obs, action, next_state, done, reward = batch

                out_states, out_dones, out_reward, _ = model(state, ext_obs, action.unsqueeze(1))

                loss1 = torch.nn.L1Loss()(out_states, next_state)
                loss2 = torch.nn.MSELoss()(out_dones, done.float().unsqueeze(1))
                loss3 = torch.nn.MSELoss()(out_reward, reward.float().unsqueeze(1))
                loss = loss1 + loss2 + loss3
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        # Early Stopping Check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            # Save the best model state.
            best_model_state = model.state_dict()
            torch.save(best_model_state, best_model_path)
            print("Validation loss decreased. Saving model.")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {patience} epochs with no improvement.")
            # Load the best model state before returning
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            break

    # Load the best model state before returning if early stopping was not triggered
    # or if the last epoch had the best validation loss
    if best_model_state is not None:
        model.load_state_dict(best_model_state)