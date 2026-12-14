import numpy as np
import torch
import torch.nn


def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    @params:
    waveform (numpy array) - the waveform
    Fs (scalar) - sampling frequency.

    @return:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step,
        then keep only the low-frequency half (the non-aliased half).
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    
    '''
    waveform = np.asarray(waveform, dtype=float)
    L = int(0.004 * Fs)
    S = int(0.002 * Fs)
    frame_length = int(0.025 * Fs)
    frame_skip = int(0.01 * Fs)
    if L < 2 or S < 1 or frame_length < 1 or frame_skip < 1:
        raise ValueError("Sampling rate is too low")

    # Pre-emphasis and wideband log-magnitude spectrogram (lecture 10).
    emphasized = np.diff(waveform)
    if len(emphasized) < L:
        return np.empty((0, L // 2), dtype=float), np.empty(0, dtype=int)
    frames = np.array([emphasized[m:m + L]
                       for m in range(0, len(emphasized) - L + 1, S)])
    mstft = np.abs(np.fft.fft(frames, axis=1))
    floor = max(0.001 * np.max(mstft), np.finfo(float).tiny)
    features = 20 * np.log10(np.maximum(floor, mstft))[:, :L // 2]

    # Energy-based VAD: 25 ms frames, 10 ms step, 10% threshold.
    labels = np.zeros(len(features), dtype=int)
    vad_frames = np.array([waveform[m:m + frame_length]
                           for m in range(0, len(waveform) - frame_length, frame_skip)])
    if len(vad_frames) == 0:
        return features, labels
    energy = np.sum(vad_frames ** 2, axis=1)
    vad = energy > 0.1 * np.max(energy)
    transitions = np.diff(np.r_[0, vad.astype(int), 0])
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    for label, (start, end) in enumerate(zip(starts, ends), 1):
        # Follow the notebook's five-to-one label mapping, including +4.
        labels[5 * start:5 * end + 4] = label
    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    @param:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step.
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    iterations (scalar) - number of iterations of training

    @return:
    model - a neural net model created in pytorch, and trained using the provided data
    lossvalues (numpy array, length=iterations) - the loss value achieved on each iteration of training

    The model should be Sequential(LayerNorm, Linear), 
    input dimension = NFEATS = number of columns in "features",
    output dimension = 1 + max(labels)

    The lossvalues should be computed using a CrossEntropy loss.
    '''
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=np.int64)
    nfeats = features.shape[1]
    nlabels = int(np.max(labels)) + 1
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(nfeats, dtype=torch.float64),
        torch.nn.Linear(nfeats, nlabels, dtype=torch.float64),
    )
    x = torch.as_tensor(features, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    lossfunction = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    lossvalues = np.zeros(iterations, dtype=float)
    model.train()
    for t in range(iterations):
        optimizer.zero_grad()
        loss = lossfunction(model(x), y)
        lossvalues[t] = loss.item()
        loss.backward()
        optimizer.step()
    return model, lossvalues

def test_neuralnet(model, features):
    '''
    @param:
    model - a neural net model created in pytorch, and trained
    features (NFRAMES, NFEATS) - numpy array
    @return:
    probabilities (NFRAMES, NLABELS) - model output, transformed by softmax, detach().numpy().
    '''
    model.eval()
    parameter = next(model.parameters())
    x = torch.as_tensor(features, dtype=parameter.dtype, device=parameter.device)
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=-1)
    return probabilities.detach().cpu().numpy()

