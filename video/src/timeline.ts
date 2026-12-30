import { Easing, interpolate } from "remotion";

export const fps = 30;

// One cut of the video. Everything that differs between cuts is here; the
// motion inside a scene is timed from the scene's start and is the same in all.
export type Schedule = {
  // Scene starts and the end, in frames.
  starts: {
    s1: number;
    s2: number;
    s3: number;
    s4: number;
    s5: number;
    s6: number;
    s7: number;
    end: number;
  };
  // How long the wafer takes to rise from flat in scene 1.
  riseFrames: number;
  // How long each test result of scene 5 stays before the next one.
  testFrames: number;
  // Background music in public/, written by scripts/make-music.mjs.
  music: string;
};

// Moments that the music marks with a bell, in frames from the scene's start:
// the frame around the pick in scene 4, the first test result in scene 5 and
// the logo in scene 7.
export const cues = { pick: 60, firstTest: 30, logo: 16 };

// 30 s: scenes start at 0, 3.5, 8.5, 12.5, 17.5, 23 and 27 s.
export const promo30: Schedule = {
  starts: {
    s1: 0,
    s2: 105,
    s3: 255,
    s4: 375,
    s5: 525,
    s6: 690,
    s7: 810,
    end: 900,
  },
  riseFrames: 45,
  testFrames: 36,
  music: "music-30.wav",
};

// 40 s: scenes start at 0, 4.5, 11, 16, 23, 31 and 36.5 s.
export const promo40: Schedule = {
  starts: {
    s1: 0,
    s2: 135,
    s3: 330,
    s4: 480,
    s5: 690,
    s6: 930,
    s7: 1095,
    end: 1200,
  },
  riseFrames: 60,
  testFrames: 54,
  music: "music-40.wav",
};

// Landing hero view: thinnest side of the wafer to the left.
const startAzimuth = 68.7;

// Camera azimuth in degrees. It depends only on the frame number. The wafer
// makes one turn by the start of the ending, which then shows the opening's
// view again.
export function azimuthAt(frame: number, { starts }: Schedule) {
  return startAzimuth + (360 * frame) / starts.s7;
}

// 0 before `from`, 1 after `to`, eased in between.
export function ramp(frame: number, from: number, to: number) {
  return interpolate(frame, [from, to], [0, 1], {
    easing: Easing.inOut(Easing.cubic),
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
}
