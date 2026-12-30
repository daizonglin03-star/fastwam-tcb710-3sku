/* Sequential, timestamp-paced playback of actual simulator frames. */
class FastWAMFramePlayer {
  constructor({fetchFrame, drawFrame, onState = () => {}, fps = 20, bufferFrames = 16}) {
    this.fetchFrame = fetchFrame;
    this.drawFrame = drawFrame;
    this.onState = onState;
    this.interval = 1000 / fps;
    this.bufferFrames = bufferFrames;
    this.generation = 0;
    this.reset(null);
  }

  reset(job) {
    this.controller?.abort();
    for (const frame of this.ready?.values() || []) frame.close?.();
    this.controller = new AbortController();
    this.generation++;
    this.job = job;
    this.cases = [];
    this.caseIndex = 0;
    this.nextFrame = 0;
    this.ready = new Map();
    this.pending = new Set();
    this.playing = false;
    this.deadline = null;
    this.terminal = false;
    this.displayed = null;
  }

  update(state) {
    if (state.job !== this.job) this.reset(state.job);
    this.terminal = ['complete', 'stopped', 'error'].includes(state.phase);
    this.cases = (state.cases || []).map(c => ({...c, complete: c.complete || this.terminal}));
    this.pump();
  }

  pump() {
    const current = this.cases[this.caseIndex];
    if (!current || current.frame < 0) return;
    const generation = this.generation, caseIndex = this.caseIndex;
    // Bounded prefetch smooths action batches without skipping any frames.
    const last = Math.min(current.frame, this.nextFrame + 47);
    for (let n = this.nextFrame; n <= last && this.pending.size < 4; n++) {
      if (this.ready.has(n) || this.pending.has(n)) continue;
      this.pending.add(n);
      const signal = this.controller.signal;
      Promise.resolve().then(() => this.fetchFrame(this.job, current.case, n, signal)).then(frame => {
        if (generation !== this.generation || caseIndex !== this.caseIndex) {
          frame.close?.();
          return;
        }
        this.ready.set(n, frame);
      }).catch(error => {
        if (generation === this.generation && error.name !== 'AbortError') this.lastError = error.message;
      }).finally(() => {
        if (generation === this.generation && caseIndex === this.caseIndex) this.pending.delete(n);
      });
    }
  }

  tick(time, visible = true) {
    if (!visible) {
      this.deadline = null;
      return;
    }
    let current = this.cases[this.caseIndex];
    if (current?.complete && this.nextFrame > current.frame) {
      this.caseIndex++;
      this.nextFrame = 0;
      this.ready.clear();
      this.pending.clear();
      this.playing = false;
      this.deadline = null;
      current = this.cases[this.caseIndex];
    }
    if (!current) {
      this.onState({mode: this.terminal ? 'done' : 'waiting', displayed: this.displayed});
      return;
    }
    this.pump();
    if (!this.playing) {
      let contiguous = 0;
      while (this.ready.has(this.nextFrame + contiguous)) contiguous++;
      const remaining = current.frame - this.nextFrame + 1;
      const needed = current.complete ? Math.min(this.bufferFrames, remaining) : this.bufferFrames;
      if (needed > 0 && contiguous >= needed) {
        this.playing = true;
        this.deadline = time;
      }
    }
    if (this.playing && (this.deadline === null || time >= this.deadline)) {
      const frame = this.ready.get(this.nextFrame);
      if (frame) {
        this.ready.delete(this.nextFrame);
        this.displayed = {case: current.case, instruction: current.instruction,
                          frame: this.nextFrame, seconds: this.nextFrame * this.interval / 1000};
        this.drawFrame(frame, this.displayed);
        frame.close?.();
        this.nextFrame++;
        // Never catch up by dropping frames after a stall or hidden tab.
        const deadline = this.deadline ?? time;
        this.deadline = time - deadline > this.interval ? time + this.interval : deadline + this.interval;
      } else {
        this.playing = false;
        this.deadline = null;
      }
    }
    this.onState({mode: this.playing ? 'playing' : 'buffering', displayed: this.displayed,
                  case: current.case, instruction: current.instruction,
                  generatedFrame: current.frame});
  }
}
globalThis.FastWAMFramePlayer = FastWAMFramePlayer;
