// Scalar transcription of tests/fixtures/comfyui_workflows/txt2img_sd15.
// The two conditioning constants are means of the fixture embedding rows
// gathered for [3,7,11,2] and [0,1,0,1]. This is a teaching fixture only.
export function diffuse(seed = 20260821, guidance = 7.5) {
  const schedule = [4, 1.10727059841156, 0.22938747704029083, 0.03, 0]
  const m = 2147483647n
  let x = Array.from({ length: 64 }, (_, i) => {
    const counter = (BigInt(seed) * 1000003n + BigInt(i)) % m
    return Number((counter * 1103515245n + 12345n) % m) / 1073741824 - 1
  })
  const frames = [x]
  for (const [k, t] of schedule.slice(0, -1).entries()) {
    x = x.map((v) => {
      const modelInput = v / Math.sqrt(1 + t * t)
      const predict = (mean) => modelInput * 0.6 + mean + t * 0.05
      const positive = predict(-0.051737063069595024)
      const negative = predict(0.06346637412207201)
      return v + (schedule[k + 1] - t) * (negative + guidance * (positive - negative))
    })
    frames.push(x)
  }
  frames.push(x.slice(0, 48).map((v) => Math.tanh(0.4 * v)))
  return frames
}
