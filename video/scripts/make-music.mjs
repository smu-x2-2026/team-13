// Synthesizes the background music of the promo's two cuts and of the demo
// into public/ as WAV files.
// No samples and no packages: every sound is computed here.
//
//   node scripts/make-music.mjs
//
// The same settings and seed always give the same bytes. Scene times and bell
// moments come from src/timeline.ts, so a change there moves the music too.
// The demo's come from public/demo/recording.json: its music is written only
// when that recording exists, and again after each new recording.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { demoSchedule } from "../src/demoTimeline.ts";
import { cues, fps, promo30, promo40 } from "../src/timeline.ts";

// ---------------------------------------------------------------------------
// Settings to adjust by ear.
// ---------------------------------------------------------------------------

// One chord per scene, S1 to S7, low to high. In D major: I, vi, IV, V, IV,
// V and I. Later scenes hold more notes, which is most of the build.
const chords = [
  ["D3", "A3", "E4"],
  ["B2", "F#3", "A3", "D4"],
  ["G2", "D3", "F#3", "B3"],
  ["A2", "E3", "A3", "C#4", "E4"],
  ["G2", "D3", "A3", "B3", "F#4", "A4"],
  ["A2", "E3", "B3", "C#4", "E4"],
  ["D2", "A2", "D3", "F#3", "A3", "E4"],
];
// Pad loudness of each scene, 0 to 1: quiet start, fullest in S5, eased in S7.
const sceneLevels = [0.45, 0.55, 0.7, 0.82, 1.0, 0.85, 0.7];

// Loudest sample of the finished file, in dBFS. Must stay below -6.
const peakDb = -8;
// Bell loudness relative to the pad at its fullest, in dB.
const bellDb = -7;
// Bell notes: the pick in S4, the three test results in S5, the logo in S7.
const bells = {
  pick: ["A5"],
  tests: [["F#5"], ["A5"], ["D6"]],
  logo: ["D5", "A5"],
};
// Seconds a bell takes to fade to a thousandth of its loudness.
const bellDecay = 2.2;

// Pad character.
const detuneCents = 5; // How far the two sines of a note sit apart.
const triangleMix = 0.35; // Triangle against the sines, 0 to 1.
const padCutoffHz = 1300; // Highs above this are rolled off.
const padAttack = 1.6; // Seconds for the first chord to come in.
const chordCrossfade = 2.0; // Seconds one chord takes to hand over to the next.
const shimmerDepth = 0.12; // Slow swell of each note, 0 is none.

// Reverb: share of the echo in the mix, and how long it rings.
const reverbMix = 0.28;
const reverbFeedback = 0.8;

const fadeIn = 0.5;
const fadeOut = 1.5;
const seed = 20261229;

// ---------------------------------------------------------------------------

const sampleRate = 48000;
const semitones = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

// "F#3" to Hz, with A4 at 440.
function hz(note) {
  const [, letter, sharp, octave] = note.match(/^([A-G])(#?)(\d)$/);
  const midi = 12 * (Number(octave) + 1) + semitones[letter] + (sharp ? 1 : 0);
  return 440 * 2 ** ((midi - 69) / 12);
}

function gain(db) {
  return 10 ** (db / 20);
}

// Seeded generator (mulberry32), so that every run gives the same file.
function random(state) {
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smooth(x) {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
}

function triangle(phase) {
  const t = phase - Math.floor(phase);
  return 4 * Math.abs(t - 0.5) - 1;
}

// Two passes of a one-pole low-pass, in place.
function lowPass(samples, cutoff) {
  const k = 1 - Math.exp((-2 * Math.PI * cutoff) / sampleRate);
  for (let pass = 0; pass < 2; pass++) {
    let y = 0;
    for (let i = 0; i < samples.length; i++) {
      y += k * (samples[i] - y);
      samples[i] = y;
    }
  }
}

// Schroeder reverb: four damped combs side by side, then two all-passes.
function reverb(dry, combMs, allPassMs) {
  const wet = new Float64Array(dry.length);
  for (const ms of combMs) {
    const size = Math.round((ms / 1000) * sampleRate);
    const line = new Float64Array(size);
    let damped = 0;
    for (let i = 0; i < dry.length; i++) {
      const out = line[i % size];
      damped += 0.35 * (out - damped);
      line[i % size] = dry[i] + damped * reverbFeedback;
      wet[i] += out / combMs.length;
    }
  }
  for (const ms of allPassMs) {
    const size = Math.round((ms / 1000) * sampleRate);
    const line = new Float64Array(size);
    for (let i = 0; i < wet.length; i++) {
      const delayed = line[i % size];
      const input = wet[i] + delayed * 0.5;
      line[i % size] = input;
      wet[i] = delayed - input * 0.5;
    }
  }
  return wet;
}

function render(schedule) {
  const { starts } = schedule;
  const sceneStarts = [
    starts.s1,
    starts.s2,
    starts.s3,
    starts.s4,
    starts.s5,
    starts.s6,
    starts.s7,
  ].map((frame) => frame / fps);
  const seconds = starts.end / fps;
  const length = Math.round(seconds * sampleRate);
  const next = random(seed);
  const pad = [new Float64Array(length), new Float64Array(length)];
  const bell = [new Float64Array(length), new Float64Array(length)];

  // Pad: each chord fades in around its scene's start and out around the next.
  chords.forEach((notes, scene) => {
    const from = sceneStarts[scene];
    const to = scene + 1 < chords.length ? sceneStarts[scene + 1] : Infinity;
    const first = Math.max(0, Math.floor((from - chordCrossfade) * sampleRate));
    const lastSample = Math.min(
      length,
      Math.ceil((to + chordCrossfade) * sampleRate),
    );
    for (const note of notes) {
      const frequency = hz(note);
      // Two sines a few cents apart, one to each side, and a triangle between.
      const voices = [
        { ratio: 2 ** (-detuneCents / 2400), pan: 0.3, level: 1, wave: Math.sin },
        { ratio: 2 ** (detuneCents / 2400), pan: 0.7, level: 1, wave: Math.sin },
        {
          ratio: 1,
          pan: 0.4 + 0.2 * next(),
          level: triangleMix,
          wave: (x) => triangle(x / (2 * Math.PI)),
        },
      ];
      const start = voices.map(() => next() * 2 * Math.PI);
      const swellRate = 0.07 + 0.08 * next();
      const swellStart = next() * 2 * Math.PI;
      // Higher notes are quieter, which keeps the chord warm.
      const noteLevel =
        (sceneLevels[scene] * Math.min(1, 196 / frequency) ** 0.5) /
        notes.length;
      for (let i = first; i < lastSample; i++) {
        const t = i / sampleRate;
        const rise =
          scene === 0
            ? smooth(t / padAttack)
            : smooth((t - from) / chordCrossfade + 0.5);
        const fall = 1 - smooth((t - to) / chordCrossfade + 0.5);
        // A sine curve, so that two chords crossing over keep their power.
        const envelope = Math.sin((rise * fall * Math.PI) / 2);
        const swell =
          1 + shimmerDepth * Math.sin(2 * Math.PI * swellRate * t + swellStart);
        const amount = noteLevel * envelope * swell;
        voices.forEach((voice, v) => {
          const value =
            amount *
            voice.level *
            voice.wave(2 * Math.PI * frequency * voice.ratio * t + start[v]);
          pad[0][i] += value * Math.cos((voice.pan * Math.PI) / 2);
          pad[1][i] += value * Math.sin((voice.pan * Math.PI) / 2);
        });
      }
    }
  });
  for (const channel of pad) lowPass(channel, padCutoffHz);

  // Bells: a soft sine with two faint overtones and a rounded start.
  // The demo lists its own bells: one for the recommendation, one for each
  // applied result and one for the logo.
  const hits = schedule.hits
    ? schedule.hits.map(({ frame, bell, index }) => [
        frame,
        bell === "tests" ? bells.tests[index % bells.tests.length] : bells[bell],
      ])
    : [
        [starts.s4 + cues.pick, bells.pick],
        ...bells.tests.map((notes, i) => [
          starts.s5 + cues.firstTest + i * schedule.testFrames,
          notes,
        ]),
        [starts.s7 + cues.logo, bells.logo],
      ];
  const partials = [
    [1, 1],
    [2, 0.22],
    [3.01, 0.06],
  ];
  hits.forEach(([frame, notes], hit) => {
    const at = frame / fps;
    const pan = 0.42 + 0.16 * (hit % 2);
    for (const note of notes) {
      const frequency = hz(note);
      const first = Math.round(at * sampleRate);
      const lastSample = Math.min(
        length,
        first + Math.round(bellDecay * 1.5 * sampleRate),
      );
      for (let i = first; i < lastSample; i++) {
        const t = i / sampleRate - at;
        const envelope =
          smooth(t / 0.012) * Math.exp((-6.9 * t) / bellDecay);
        let value = 0;
        for (const [ratio, level] of partials)
          value +=
            level *
            Math.exp((-6.9 * t * (ratio - 1)) / bellDecay) *
            Math.sin(2 * Math.PI * frequency * ratio * t);
        value *= envelope / notes.length;
        bell[0][i] += value * Math.cos((pan * Math.PI) / 2);
        bell[1][i] += value * Math.sin((pan * Math.PI) / 2);
      }
    }
  });

  // Level the pad first, so that bellDb means the same in every cut.
  const padPeak = Math.max(...pad.map((c) => c.reduce((m, v) => Math.max(m, Math.abs(v)), 0)));
  const combs = [
    [29.7, 37.1, 41.1, 43.7],
    [30.5, 36.3, 42.3, 45.1],
  ];
  const mixed = pad.map((channel, c) => {
    const dry = new Float64Array(length);
    for (let i = 0; i < length; i++)
      dry[i] = channel[i] / padPeak + bell[c][i] * gain(bellDb);
    const wet = reverb(dry, combs[c], [5.0, 1.7]);
    for (let i = 0; i < length; i++) {
      const t = i / sampleRate;
      const fade =
        smooth(t / fadeIn) * smooth((seconds - t) / fadeOut);
      dry[i] = (dry[i] * (1 - reverbMix) + wet[i] * reverbMix) * fade;
    }
    return dry;
  });

  // Scale the whole file so that its loudest sample sits at peakDb.
  const peak = Math.max(
    ...mixed.map((c) => c.reduce((m, v) => Math.max(m, Math.abs(v)), 0)),
  );
  const scale = gain(peakDb) / peak;
  const data = Buffer.alloc(length * 4);
  let loudest = 0;
  let clipped = 0;
  let squares = 0;
  for (let i = 0; i < length; i++) {
    for (let c = 0; c < 2; c++) {
      const value = Math.round(mixed[c][i] * scale * 32767);
      if (Math.abs(value) >= 32767) clipped++;
      loudest = Math.max(loudest, Math.abs(value));
      squares += value * value;
      data.writeInt16LE(Math.max(-32768, Math.min(32767, value)), (i * 2 + c) * 2);
    }
  }

  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write("WAVEfmt ", 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(2, 22); // channels
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 4, 28);
  header.writeUInt16LE(4, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(data.length, 40);
  const file = Buffer.concat([header, data]);
  return {
    file,
    seconds,
    peakDb: 20 * Math.log10(loudest / 32768),
    rmsDb: 10 * Math.log10(squares / (length * 2) / 32768 ** 2),
    clipped,
    bellTimes: hits.map(([frame]) => (frame / fps).toFixed(2)),
  };
}

if (peakDb > -6) throw new Error("peakDb must not be above -6 dBFS");
if (chords.length !== 7 || sceneLevels.length !== 7)
  throw new Error("chords and sceneLevels need one entry per scene");

const folder = new URL("../public/", import.meta.url);
mkdirSync(folder, { recursive: true });
const schedules = [promo30, promo40];
const recording = new URL("demo/recording.json", folder);
if (existsSync(recording))
  schedules.push(demoSchedule(JSON.parse(readFileSync(recording, "utf8"))));
else console.log("No public/demo/recording.json: the demo's music is skipped.");
for (const schedule of schedules) {
  const result = render(schedule);
  writeFileSync(new URL(schedule.music, folder), result.file);
  console.log(
    [
      schedule.music,
      `${result.seconds} s`,
      `peak ${result.peakDb.toFixed(2)} dBFS`,
      `rms ${result.rmsDb.toFixed(2)} dBFS`,
      `clipped samples ${result.clipped}`,
      `bells at ${result.bellTimes.join(", ")} s`,
      `sha256 ${createHash("sha256").update(result.file).digest("hex").slice(0, 16)}`,
    ].join(" | "),
  );
}
