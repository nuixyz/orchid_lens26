// ---------------------------------------------------------------------------
// Model + preprocessing config for orchid_bmea_vit_plus.tflite
//
// Taken from the training notebook (orchid_bmeavit_kaggle.ipynb):
//   eval_transform = Resize((64, 64)) -> ToTensor() -> Normalize([0.5]*3, [0.5]*3)
// i.e. plain (aspect-squashing) resize to 64x64, RGB, pixel/255, then (x - 0.5) / 0.5,
// which maps every channel to the range [-1, 1]. Layout is NCHW float32.
// ---------------------------------------------------------------------------
export const INPUT_SIZE = 64;
export const NUM_CLASSES = 72;

export const MEAN: [number, number, number] = [0.5, 0.5, 0.5];
export const STD: [number, number, number] = [0.5, 0.5, 0.5];

// ---------------------------------------------------------------------------
// Result stability ("lock-in") -- tune these if it feels too sticky / too jumpy
// ---------------------------------------------------------------------------
export const SMOOTHING = 0.7; // per-frame EMA on probabilities (higher = steadier, slower to react)

export const LOCK_THRESHOLD = 0.5; // a species must reach this smoothed probability to be shown...
export const LOCK_FRAMES = 10; // ...for this many consecutive frames (about 0.5 s)

export const KEEP_THRESHOLD = 0.2; // a shown species stays up while it is at least this likely
export const RELEASE_MS = 3000; // ...and is only removed after it has been below that for this long

export const SWITCH_THRESHOLD = 0.7; // another species must beat this to replace the shown one
export const SWITCH_FRAMES = 15; // ...for this many consecutive frames
export const MIN_HOLD_MS = 3000; // ...and the shown species has been up at least this long

export const UI_REFRESH_MS = 1000; // confidence meter / alternatives update at most this often

// Text-to-speech
export const TTS_LANGUAGE = 'en-US'; // try 'it-IT' if Latin names sound better with Italian vowels
export const TTS_RATE = 0.8; // 1.0 = normal; a bit slower helps with scientific names
