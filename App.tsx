import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Linking,
  Pressable,
  StatusBar,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameOutput,
} from 'react-native-vision-camera';
import { useResizer } from 'react-native-vision-camera-resizer';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { scheduleOnRN } from 'react-native-worklets';
import * as Speech from 'expo-speech';

import { CLASS_NAMES } from './src/classes';
import { speakableName } from './src/speech';
import {
  INPUT_SIZE,
  KEEP_THRESHOLD,
  LOCK_FRAMES,
  LOCK_THRESHOLD,
  MEAN,
  MIN_HOLD_MS,
  NUM_CLASSES,
  RELEASE_MS,
  SMOOTHING,
  STD,
  SWITCH_FRAMES,
  SWITCH_THRESHOLD,
  TTS_LANGUAGE,
  TTS_RATE,
} from './src/config';

type Locked = { index: number; name: string; since: number };

export default function App() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const model = useTensorflowModel(
    require('./assets/model/orchid_bmea_vit_plus.tflite'),
    []
  );

  // Frame -> 64x64 RGB uint8 (HWC, interleaved), done on the GPU.
  const { resizer } = useResizer({
    width: INPUT_SIZE,
    height: INPUT_SIZE,
    channelOrder: 'rgb',
    dataType: 'uint8',
    scaleMode: 'cover',
    pixelLayout: 'interleaved',
  });

  // What the user sees: one "locked" species that stays up until we are sure it is gone.
  const [locked, setLocked] = useState<Locked | null>(null);
  const [speaking, setSpeaking] = useState(false);

  const ema = useRef<Float32Array>(new Float32Array(NUM_CLASSES));
  const lockedRef = useRef<Locked | null>(null);
  const candidate = useRef({ index: -1, frames: 0 });
  const lastGoodAt = useRef(0);

  const stopSpeech = useCallback(() => {
    Speech.stop();
    setSpeaking(false);
  }, []);

  const lockTo = useCallback((index: number, now: number) => {
    const next = { index, name: CLASS_NAMES[index], since: now };
    lockedRef.current = next;
    lastGoodAt.current = now;
    candidate.current = { index: -1, frames: 0 };
    Speech.stop();
    setSpeaking(false);
    setLocked(next);
  }, []);

  const unlock = useCallback(() => {
    lockedRef.current = null;
    candidate.current = { index: -1, frames: 0 };
    Speech.stop();
    setSpeaking(false);
    setLocked(null);
  }, []);

  // "Scan again": drop the current result and forget the recent history.
  const scanAgain = useCallback(() => {
    ema.current.fill(0);
    unlock();
  }, [unlock]);

  // Runs on the JS thread for every frame; receives softmax probabilities from the worklet.
  const onProbs = useCallback(
    (probs: number[]) => {
      const now = Date.now();
      const s = ema.current;
      let topIdx = 0;
      for (let i = 0; i < NUM_CLASSES; i++) {
        s[i] = SMOOTHING * s[i] + (1 - SMOOTHING) * probs[i];
        if (s[i] > s[topIdx]) topIdx = i;
      }
      const topProb = s[topIdx];
      const cur = lockedRef.current;

      if (cur == null) {
        // Not showing anything yet: need a clear, consistent leader before we show it.
        if (topProb >= LOCK_THRESHOLD) {
          const c = candidate.current;
          c.frames = c.index === topIdx ? c.frames + 1 : 1;
          c.index = topIdx;
          if (c.frames >= LOCK_FRAMES) lockTo(topIdx, now);
        } else {
          candidate.current = { index: -1, frames: 0 };
        }
        return;
      }

      // Showing something: keep it until it is clearly gone or clearly replaced.
      if (s[cur.index] >= KEEP_THRESHOLD) lastGoodAt.current = now;

      if (topIdx !== cur.index && topProb >= SWITCH_THRESHOLD) {
        const c = candidate.current;
        c.frames = c.index === topIdx ? c.frames + 1 : 1;
        c.index = topIdx;
        if (c.frames >= SWITCH_FRAMES && now - cur.since >= MIN_HOLD_MS) {
          lockTo(topIdx, now);
          return;
        }
      } else {
        candidate.current = { index: -1, frames: 0 };
      }

      if (now - lastGoodAt.current > RELEASE_MS) unlock();
    },
    [lockTo, unlock]
  );

  const toggleSpeech = useCallback(() => {
    if (locked == null) return;
    if (speaking) {
      stopSpeech();
      return;
    }
    setSpeaking(true);
    Speech.speak(speakableName(locked.name), {
      language: TTS_LANGUAGE,
      rate: TTS_RATE,
      onDone: () => setSpeaking(false),
      onStopped: () => setSpeaking(false),
      onError: () => setSpeaking(false),
    });
  }, [locked, speaking, stopSpeech]);

  useEffect(() => () => void Speech.stop(), []);

  const frameOutput = useFrameOutput({
    pixelFormat: 'yuv',
    dropFramesWhileBusy: true,
    enablePhysicalBufferRotation: true, // upright frames, like a photo
    onFrame(frame) {
      'worklet';
      if (model.state !== 'loaded' || resizer == null) {
        frame.dispose();
        return;
      }

      const resized = resizer.resize(frame);
      frame.dispose();
      const rgb = new Uint8Array(resized.getPixelBuffer());
      resized.dispose();

      const plane = INPUT_SIZE * INPUT_SIZE;
      if (rgb.length !== plane * 3) return; // unexpected layout, skip frame

      // HWC uint8 -> NCHW float32, normalized (model expects NCHW).
      const input = new Float32Array(plane * 3);
      for (let i = 0; i < plane; i++) {
        const p = i * 3;
        input[i] = (rgb[p] / 255 - MEAN[0]) / STD[0];
        input[plane + i] = (rgb[p + 1] / 255 - MEAN[1]) / STD[1];
        input[2 * plane + i] = (rgb[p + 2] / 255 - MEAN[2]) / STD[2];
      }

      const outputs = model.model.runSync([input.buffer]);
      const logits = new Float32Array(outputs[0]!);

      // Softmax (output is raw logits).
      let max = -Infinity;
      for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
      let sum = 0;
      const probs = new Array<number>(logits.length);
      for (let i = 0; i < logits.length; i++) {
        const e = Math.exp(logits[i] - max);
        probs[i] = e;
        sum += e;
      }
      for (let i = 0; i < probs.length; i++) probs[i] /= sum;

      scheduleOnRN(onProbs, probs);
    },
  });

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>Camera access needed</Text>
        <Text style={styles.sub}>
          The app identifies orchids from the live camera feed.
        </Text>
        <Pressable style={styles.button} onPress={requestPermission}>
          <Text style={styles.buttonText}>Grant permission</Text>
        </Pressable>
        <Pressable onPress={() => Linking.openSettings()}>
          <Text style={styles.link}>Open settings</Text>
        </Pressable>
      </View>
    );
  }

  if (device == null) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>No camera found</Text>
      </View>
    );
  }

  return (
    <View style={styles.fill}>
      <StatusBar barStyle="light-content" />
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        outputs={[frameOutput]}
      />

      {model.state === 'loading' && (
        <View style={styles.loading}>
          <ActivityIndicator color="#fff" />
          <Text style={styles.loadingText}>Loading model…</Text>
        </View>
      )}
      {model.state === 'error' && (
        <View style={styles.loading}>
          <Text style={styles.loadingText}>
            Model failed to load: {String(model.error)}
          </Text>
        </View>
      )}

      <View style={styles.card}>
        {locked != null ? (
          <>
            <Text style={styles.name}>{locked.name}</Text>
            <View style={styles.row}>
              <Pressable style={styles.speakBtn} onPress={toggleSpeech}>
                <Text style={styles.speakText}>{speaking ? '⏹  Stop' : '🔊  Pronounce'}</Text>
              </Pressable>
              <Pressable style={styles.scanBtn} onPress={scanAgain}>
                <Text style={styles.scanText}>Scan again</Text>
              </Pressable>
            </View>
          </>
        ) : (
          <Text style={styles.hint}>Point the camera at an orchid</Text>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  fill: { flex: 1, backgroundColor: '#000' },
  center: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
    backgroundColor: '#111',
  },
  title: { color: '#fff', fontSize: 20, fontWeight: '600', marginBottom: 8 },
  sub: { color: '#aaa', textAlign: 'center', marginBottom: 20 },
  button: {
    backgroundColor: '#a855f7',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
    marginBottom: 12,
  },
  buttonText: { color: '#fff', fontWeight: '600' },
  link: { color: '#c084fc' },
  loading: {
    position: 'absolute',
    top: 70,
    alignSelf: 'center',
    flexDirection: 'row',
    gap: 8,
    backgroundColor: 'rgba(0,0,0,0.6)',
    padding: 10,
    borderRadius: 10,
  },
  loadingText: { color: '#fff' },
  card: {
    position: 'absolute',
    left: 15,
    right: 15,
    bottom: 38,
    padding: 15,
    borderRadius: 16,
    backgroundColor: 'rgba(0,0,0,0.65)',
    minHeight: 64,
  },
  name: { color: '#fff', fontSize: 20, fontWeight: '700' },
  hint: { color: '#ddd', fontSize: 16, textAlign: 'center' },
  row: { flexDirection: 'row', gap: 10, marginTop: 16 },
  speakBtn: {
    flex: 1,
    backgroundColor: '#a855f7',
    paddingVertical: 11,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
  },
  speakText: { color: '#fff', fontWeight: '600' },
  scanBtn: {
    paddingHorizontal: 16,
    paddingVertical: 11,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.35)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  scanText: { color: '#fff' },
});
