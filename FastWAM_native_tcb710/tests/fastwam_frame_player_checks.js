/* Run in a JS context after loading fastwam_inference_player.js. */
async function checkFastWAMFramePlayer() {
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const drawn = [];
  const player = new FastWAMFramePlayer({
    fetchFrame: async (job, scene, n) => ({job, scene, n, close() {}}),
    drawFrame: (image, meta) => drawn.push({job: image.job, scene: image.scene, n: meta.frame, time}),
    bufferFrames: 4
  });
  let time = 0;
  const flush = async () => { for (let n = 0; n < 8; n++) await Promise.resolve(); };
  const state = (last, complete = false) => ({job: 'one', phase: complete ? 'complete' : 'running',
    cases: [{case: 'a', instruction: 'A', frame: last, complete}]});
  player.update(state(7));
  for (time = 0; time < 1500; time += 10) { await flush(); player.tick(time); }
  assert(drawn.map(x => x.n).join(',') === '0,1,2,3,4,5,6,7', 'Frames skipped before stall');
  assert(drawn.slice(1).every((x, i) => x.time - drawn[i].time === 50), 'Playback is not 20 Hz');
  player.update(state(19, true));
  for (; time < 3500; time += 10) { await flush(); player.tick(time); }
  assert(drawn.length === 20 && drawn.every((x, i) => x.n === i), 'Burst delivery skipped frames');
  const oldCount = drawn.length;
  player.update({job: 'two', phase: 'complete', cases: [
    {case: 'b', frame: 3, complete: true}, {case: 'c', frame: 2, complete: true}]});
  for (; time < 5000; time += 10) { await flush(); player.tick(time); }
  assert(drawn.slice(oldCount).map(x => x.scene + x.n).join(',') === 'b0,b1,b2,b3,c0,c1,c2',
         'Case transitions mixed frames');
  const waiting = [];
  const switcher = new FastWAMFramePlayer({fetchFrame: (...args) => new Promise(resolve => waiting.push({args, resolve})),
    drawFrame: image => { assert(image.job === 'new', 'Stale request reached new job'); }, bufferFrames: 1});
  switcher.update({job: 'old', phase: 'complete', cases: [{case: 'a', frame: 0, complete: true}]});
  await flush();
  switcher.update({job: 'new', phase: 'complete', cases: [{case: 'b', frame: 0, complete: true}]});
  await flush();
  for (const pending of waiting) pending.resolve({job: pending.args[0], close() {}});
  await flush();
  switcher.tick(0);
  assert(switcher.displayed?.case === 'b', 'New job was not displayed');
  switcher.update({job: 'cancelled', phase: 'stopped', cases: [{case: 'empty', frame: -1, complete: true}]});
  switcher.tick(10);
  assert(switcher.caseIndex === 1, 'Cancellation before first frame never finished playback');
  return '20 Hz timing, burst buffering, no frame skipping, case transitions and stale-request isolation passed';
}
