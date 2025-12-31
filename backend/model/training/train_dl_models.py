# train_dl_models.py
import numpy as np
from data_preprocessing import X_train, X_test, y_train, y_test, class_weights_dict, num_classes
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Dense, Dropout, GRU, LSTM, Conv1D, Flatten, concatenate
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import os
import pandas as pd

# ------------------- Directories -------------------
os.makedirs('models/dl', exist_ok=True)

# ------------------- Apply SMOTE Oversampling -------------------
print("Applying SMOTE oversampling...")
smote = SMOTE(random_state=42, k_neighbors=1)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# ------------------- Reshape for RNN/CNN -------------------
X_train_rnn = X_train_res.reshape((X_train_res.shape[0], X_train_res.shape[1], 1))
X_test_rnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# ------------------- Model Builders -------------------
def build_gru(activation='relu'):
    return Sequential([
        GRU(32, activation=activation, input_shape=(X_train_rnn.shape[1], 1)),
        Dropout(0.2),
        Dense(16, activation=activation),
        Dense(num_classes, activation='softmax')
    ])

def build_lstm(activation='relu'):
    return Sequential([
        LSTM(32, activation=activation, input_shape=(X_train_rnn.shape[1], 1)),
        Dropout(0.2),
        Dense(16, activation=activation),
        Dense(num_classes, activation='softmax')
    ])

def build_cnn(activation='relu'):
    return Sequential([
        Conv1D(32, kernel_size=2, activation=activation, input_shape=(X_train_rnn.shape[1],1)),
        Flatten(),
        Dropout(0.2),
        Dense(16, activation=activation),
        Dense(num_classes, activation='softmax')
    ])

def build_gru_lstm(activation='relu'):
    inp = Input(shape=(X_train_rnn.shape[1],1))
    gru = GRU(16, activation=activation)(inp)
    lstm = LSTM(16, activation=activation)(inp)
    x = concatenate([gru,lstm])
    x = Dropout(0.2)(x)
    x = Dense(32, activation=activation)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp,out)

def build_lstm_cnn(activation='relu'):
    inp = Input(shape=(X_train_rnn.shape[1],1))
    lstm = LSTM(16, activation=activation)(inp)
    cnn = Conv1D(16, kernel_size=2, activation=activation)(inp)
    cnn = Flatten()(cnn)
    x = concatenate([lstm, cnn])
    x = Dropout(0.2)(x)
    x = Dense(32, activation=activation)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp,out)

def build_cnn_gru(activation='relu'):
    inp = Input(shape=(X_train_rnn.shape[1],1))
    cnn = Conv1D(16, kernel_size=2, activation=activation)(inp)
    cnn = Flatten()(cnn)
    gru = GRU(16, activation=activation)(inp)
    x = concatenate([cnn, gru])
    x = Dropout(0.2)(x)
    x = Dense(32, activation=activation)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp,out)

def build_gru_lstm_cnn(activation='relu'):
    inp = Input(shape=(X_train_rnn.shape[1],1))
    gru = GRU(16, activation=activation)(inp)
    lstm = LSTM(16, activation=activation)(inp)
    cnn = Conv1D(16, kernel_size=2, activation=activation)(inp)
    cnn = Flatten()(cnn)
    x = concatenate([gru, lstm, cnn])
    x = Dropout(0.2)(x)
    x = Dense(32, activation=activation)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp,out)

# ------------------- Helper: Train & Evaluate -------------------
def train_and_evaluate(model, model_name, optimizer='adam', activation='relu', epochs=10, batch_size=32):
    print(f"\nTraining {model_name} with optimizer={optimizer}, activation={activation}...")
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    model.fit(X_train_rnn, y_train_res,
              epochs=epochs,
              batch_size=batch_size,
              verbose=1,
              validation_data=(X_test_rnn, y_test),
              callbacks=[early_stop])
    
    y_pred = np.argmax(model.predict(X_test_rnn), axis=1)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')

    print(f"\n--- {model_name} Summary ---")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy       : {acc:.4f}")
    print(f"F1_macro       : {f1_macro:.4f}")
    print(f"F1_weighted    : {f1_weighted:.4f}")
    print(f"Precision_macro: {precision_macro:.4f}")
    print(f"Recall_macro   : {recall_macro:.4f}")

    model.save(f'models/dl/{model_name}_{optimizer}_{activation}.keras')
    print(f"{model_name} saved!\n")
    
    return {
        'Model': model_name,
        'Optimizer': optimizer,
        'Activation': activation,
        'Accuracy': acc,
        'F1_macro': f1_macro,
        'F1_weighted': f1_weighted,
        'Precision_macro': precision_macro,
        'Recall_macro': recall_macro
    }

# ------------------- Sweep Config -------------------
optimizers = ['adam', 'rmsprop', 'sgd']
activations = ['relu', 'tanh', 'elu']

model_builders = {
    'GRU': build_gru,
    'LSTM': build_lstm,
    'CNN': build_cnn,
    'GRU_LSTM': build_gru_lstm,
    'LSTM_CNN': build_lstm_cnn,
    'CNN_GRU': build_cnn_gru,
    'GRU_LSTM_CNN': build_gru_lstm_cnn
}

# ------------------- Run Sweep -------------------
results = []
for opt in optimizers:
    for act in activations:
        for name, builder in model_builders.items():
            model = builder(activation=act)
            res = train_and_evaluate(model, name, optimizer=opt, activation=act)
            results.append(res)

# ------------------- Display Results Table & Best -------------------
df_results = pd.DataFrame(results)
print("\n========== All Results ==========")
print(df_results)

best_result = max(results, key=lambda x: x['F1_macro'])
print("\nBest combination based on F1_macro:")
print(best_result)

print("All models trained and metrics displayed successfully!")
