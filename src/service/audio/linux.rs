// SPDX-License-Identifier: GPL-3.0-only
//! Linux PCM playback with the same interface as the WinMM player. A worker
//! thread does non-blocking ALSA writes. Progress comes from the clock, capped
//! by what was handed to the device, because plugin delay reports are not
//! dependable and a blocking write can hang on some of them.

use super::{check_pcm, start_frame};
use crate::core::media::audio::DecodedAudio;
use alsa::pcm::{Access, Format, HwParams, PCM};
use alsa::{Direction, ValueOr};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// `EAGAIN` on Linux: the non-blocking device has no room yet.
const EAGAIN: i32 = 11;

const PERIOD_MICROS: u32 = 50_000;
/// Small buffers underrun and stall the PulseAudio plugin. Pause and stop drop
/// the queued audio, so a longer buffer does not delay controls.
const BUFFER_MICROS: u32 = 200_000;
/// Rough time between the first write and audible output.
const OUTPUT_LATENCY: Duration = Duration::from_millis(40);
/// A device that accepts nothing for this long is reset.
const STALL_LIMIT: Duration = Duration::from_millis(300);

/// Playback state shared with the device callback. Frames are per channel.
struct Transport {
    audio: Arc<DecodedAudio>,
    /// Next frame to hand to the device, or the resume point while paused.
    cursor: usize,
    /// The frame where play began; it becomes audible at `audible_at`.
    floor: usize,
    audible_at: Instant,
    volume: u32,
    playing: bool,
    failed: bool,
    /// Bumped by every control call so the worker discards queued audio.
    generation: u64,
    quit: bool,
}

impl Transport {
    fn new(audio: Arc<DecodedAudio>) -> Self {
        Self {
            audio,
            cursor: 0,
            floor: 0,
            audible_at: Instant::now(),
            volume: 100,
            playing: false,
            failed: false,
            generation: 0,
            quit: false,
        }
    }

    fn frames(&self) -> usize {
        self.audio.samples.len() / usize::from(self.audio.channels)
    }

    fn start(&mut self, frame: usize, now: Instant) {
        (self.cursor, self.floor) = (frame, frame);
        self.audible_at = now;
        self.playing = true;
    }

    fn fill(&mut self, out: &mut [i16], latency: Duration, now: Instant) {
        out.fill(0);
        if !self.playing || self.cursor >= self.frames() {
            return;
        }
        let channels = usize::from(self.audio.channels);
        let source = &self.audio.samples[self.cursor * channels..];
        let count = source.len().min(out.len()) / channels * channels;
        if self.volume >= 100 {
            out[..count].copy_from_slice(&source[..count]);
        } else {
            let gain = self.volume as f32 / 100.0;
            for (target, &sample) in out.iter_mut().zip(&source[..count]) {
                *target = (f32::from(sample) * gain) as i16;
            }
        }
        if self.cursor == self.floor {
            self.audible_at = now + latency;
        }
        self.cursor += count / channels;
    }

    /// The frame being heard: elapsed time, never past what was handed over.
    fn position(&self, now: Instant) -> usize {
        if !self.playing {
            return self.cursor;
        }
        let rate = f64::from(self.audio.sample_rate);
        let offset = match now.checked_duration_since(self.audible_at) {
            Some(after) => after.as_secs_f64(),
            None => -self.audible_at.duration_since(now).as_secs_f64(),
        };
        let frame = (self.floor as f64 + offset * rate).max(0.0) as usize;
        frame.clamp(self.floor, self.cursor)
    }
}

type Shared = (Mutex<Transport>, Condvar);

fn lock(transport: &Mutex<Transport>) -> MutexGuard<'_, Transport> {
    transport.lock().unwrap_or_else(PoisonError::into_inner)
}

fn device_error(error: impl std::fmt::Display) -> String {
    format!("音频设备错误: {error}")
}

fn open_device(channels: u16, rate: u32) -> alsa::Result<PCM> {
    let pcm = PCM::new("default", Direction::Playback, true)?;
    {
        let params = HwParams::any(&pcm)?;
        params.set_access(Access::RWInterleaved)?;
        params.set_format(Format::s16())?;
        params.set_channels(u32::from(channels))?;
        params.set_rate(rate, ValueOr::Nearest)?;
        params.set_buffer_time_near(BUFFER_MICROS, ValueOr::Nearest)?;
        params.set_period_time_near(PERIOD_MICROS, ValueOr::Nearest)?;
        pcm.hw_params(&params)?;
        let software = pcm.sw_params_current()?;
        // Start on the first period so very short clips are not held back.
        software.set_start_threshold(pcm.hw_params_current()?.get_period_size()?)?;
        pcm.sw_params(&software)?;
    }
    Ok(pcm)
}

fn feed(pcm: &PCM, shared: &Shared, channels: usize, rate: u32) -> alsa::Result<()> {
    let period = (rate as usize / 20).max(1);
    let mut chunk = vec![0i16; period * channels];
    let io = pcm.io_i16()?;
    let mut generation = 0;
    let (mutex, wake) = shared;
    loop {
        let mut transport = lock(mutex);
        if transport.quit {
            return Ok(());
        }
        if transport.generation != generation {
            generation = transport.generation;
            pcm.drop()?;
            pcm.prepare()?;
        }
        if !transport.playing || transport.cursor >= transport.frames() {
            drop(wake.wait(transport).unwrap_or_else(PoisonError::into_inner));
            continue;
        }
        transport.fill(&mut chunk, OUTPUT_LATENCY, Instant::now());
        drop(transport);

        let mut written = 0;
        let mut progressed = Instant::now();
        while written < period {
            match io.writei(&chunk[written * channels..]) {
                Ok(frames) => {
                    written += frames;
                    progressed = Instant::now();
                }
                Err(error) if error.errno() == EAGAIN => {
                    let transport = lock(mutex);
                    if transport.quit || transport.generation != generation {
                        break;
                    }
                    if progressed.elapsed() >= STALL_LIMIT {
                        pcm.drop()?;
                        pcm.prepare()?;
                        progressed = Instant::now();
                    }
                    // Control calls notify, so pause and stop stay responsive.
                    drop(wake.wait_timeout(transport, Duration::from_millis(5)));
                }
                // Underruns and suspends recover; a lost device does not.
                Err(error) => pcm.try_recover(error, true)?,
            }
        }
    }
}

pub struct AudioPlayer {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl AudioPlayer {
    pub fn new(audio: Arc<DecodedAudio>) -> Result<Self, String> {
        check_pcm(&audio)?;
        let (channels, rate) = (usize::from(audio.channels), audio.sample_rate);
        let pcm = open_device(audio.channels, rate).map_err(device_error)?;
        let shared: Arc<Shared> = Arc::new((Mutex::new(Transport::new(audio)), Condvar::new()));
        let worker_shared = shared.clone();
        let worker = std::thread::Builder::new()
            .name("arad-audio".into())
            .spawn(move || {
                if feed(&pcm, &worker_shared, channels, rate).is_err() {
                    lock(&worker_shared.0).failed = true;
                }
            })
            .map_err(device_error)?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// Applies a transport change and wakes the worker.
    fn control(&self, change: impl FnOnce(&mut Transport)) -> Result<(), String> {
        let mut transport = lock(&self.shared.0);
        if transport.failed {
            return Err(device_error("设备已断开"));
        }
        change(&mut transport);
        transport.generation += 1;
        self.shared.1.notify_one();
        Ok(())
    }

    pub fn play_from(&mut self, seconds: f64, volume: u32) -> Result<(), String> {
        self.control(|transport| {
            let frames = transport.frames();
            let frame = start_frame(seconds, frames, transport.audio.sample_rate);
            transport.volume = volume;
            transport.start(frame, Instant::now());
        })
    }

    pub fn pause(&mut self) -> Result<(), String> {
        self.control(|transport| {
            transport.cursor = transport.position(Instant::now());
            transport.playing = false;
        })
    }

    pub fn resume(&mut self) -> Result<(), String> {
        self.control(|transport| {
            let frame = transport.cursor;
            transport.start(frame, Instant::now());
        })
    }

    pub fn stop(&mut self) -> Result<(), String> {
        self.control(|transport| {
            transport.playing = false;
            (transport.cursor, transport.floor) = (0, 0);
        })
    }

    pub fn position(&self) -> f64 {
        let transport = lock(&self.shared.0);
        let rate = f64::from(transport.audio.sample_rate);
        (transport.position(Instant::now()) as f64 / rate).min(transport.audio.duration_seconds())
    }

    pub fn is_playing(&self) -> bool {
        let (playing, failed, duration) = {
            let transport = lock(&self.shared.0);
            (
                transport.playing,
                transport.failed,
                transport.audio.duration_seconds(),
            )
        };
        playing && !failed && self.position() < duration
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        lock(&self.shared.0).quit = true;
        self.shared.1.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::media::audio::AudioFormat;

    fn transport() -> Transport {
        Transport::new(Arc::new(DecodedAudio {
            format: AudioFormat::Wav,
            channels: 2,
            sample_rate: 1000,
            samples: (0..2000).map(|sample| sample as i16).collect(),
        }))
    }

    #[test]
    fn position_trails_the_device_by_its_latency_and_reaches_the_end() {
        let mut transport = transport();
        let now = Instant::now();
        let latency = Duration::from_millis(100);
        transport.start(0, now);
        let mut out = [0i16; 1200];
        transport.fill(&mut out, latency, now);
        assert_eq!(transport.position(now), 0);
        assert_eq!(transport.position(now + latency * 3), 200);
        transport.fill(&mut out, latency, now + Duration::from_millis(600));
        transport.fill(&mut out, latency, now + Duration::from_millis(900));
        assert_eq!(out, [0; 1200]);
        assert_eq!(transport.position(now + Duration::from_secs(5)), 1000);
    }

    #[test]
    fn gain_applies_to_the_original_samples_from_the_seek_point() {
        let mut transport = transport();
        let now = Instant::now();
        transport.volume = 50;
        transport.start(10, now);
        let mut out = [7i16; 4];
        transport.fill(&mut out, Duration::ZERO, now);
        assert_eq!(out, [10, 10, 11, 11]);
        transport.playing = false;
        transport.fill(&mut out, Duration::ZERO, now);
        assert_eq!(out, [0; 4]);
    }
}
