import numpy as np


def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    frame_length = int(0.025 * Fs)
    step = int(0.01 * Fs)
    waveform = np.asarray(waveform, dtype=float)
    if frame_length < 1 or step < 1:
        raise ValueError("Sampling rate is too low")
    if len(waveform) < frame_length:
        return []

    # Compute the short-time energy of each frame.
    frames = np.array([waveform[m:m + frame_length]
                       for m in range(0, len(waveform) - frame_length + 1, step)])
    energy = np.sum(np.square(frames), axis=1)
    vad = energy > 0.1 * np.max(energy)

    # Find transitions from silence to speech and back to silence.
    changes = np.diff(np.r_[0, vad.astype(int), 0])
    start_times = np.where(changes == 1)[0] * step
    end_times = np.where(changes == -1)[0] * step
    segments = [waveform[start:end] for start, end in zip(start_times, end_times)]
    return segments

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    N = int(0.004 * Fs)
    S = int(0.002 * Fs)
    if N < 2 or S < 1:
        raise ValueError("Sampling rate is too low")
    models = []

    for segment in segments:
        x = np.asarray(segment, dtype=float)
        # Pre-emphasis by first differencing, as in the lecture.
        x = np.diff(x)
        if len(x) < N:
            x = np.pad(x, (0, N - len(x)))

        frames = np.array([x[m:m + N]
                           for m in range(0, len(x) - N + 1, S)])
        mstft = np.abs(np.fft.fft(frames, axis=1))

        # Convert magnitude to dB with the lecture's 1% magnitude floor.
        floor = max(0.01 * np.max(mstft), np.finfo(float).tiny)
        sgram = 20 * np.log10(np.maximum(floor, mstft))

        # Keep the low-frequency half and average over time.
        models.append(np.mean(sgram[:, :N // 2], axis=0))

    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    testsegments = VAD(testspeech, Fs)
    testspectra = segments_to_models(testsegments, Fs)
    sims = np.zeros((len(models), len(testspectra)))

    # Compare each model with each test segment using cosine similarity.
    for y, model in enumerate(models):
        m = np.asarray(model, dtype=float)
        for k, spectrum in enumerate(testspectra):
            x = np.asarray(spectrum, dtype=float)
            denominator = np.linalg.norm(x) * np.linalg.norm(m)
            if denominator > 0:
                sims[y, k] = np.dot(x, m) / denominator

    # The row with maximum similarity determines each segment's label.
    test_outputs = [labels[np.argmax(sims[:, k])]
                    for k in range(len(testspectra))]
    return sims, test_outputs


