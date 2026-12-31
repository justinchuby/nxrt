// A reading step focuses a location. It never replaces the machine.
const locations = {
  search: 'inside feasible objective contracts overfit loop',
  overview: 'purpose architecture scope',
  package: 'primitives vision importers author weights package interfaces resolution',
  workflow: 'bindings functions generate music policy',
  tensor: 'diffusion',
  services: 'sdk host abi schedule budget broker assistant server',
  memory: 'state pages fork handoff speculate lifetime layout agent',
  placement: 'portable capabilities placement pressure deploy',
  providers: 'probe',
  provider: 'ep lower shapes replay',
  session: 'cover fusion',
  kernel: 'kernel',
  device: 'batching speech',
  cluster: 'ranks parallel offload prefetch',
}
export const readingViews = Object.fromEntries(
  Object.entries(locations).flatMap(([pose, ids]) => ids.split(' ').map((id) => [id, pose])),
)
readingViews.evidence = 'overview'
export const modelForPage = {
  music: 'ace',
  generate: 'code',
  bindings: 'code',
  state: 'code',
  pages: 'code',
  fork: 'code',
  speculate: 'code',
  agent: 'code',
  handoff: 'code',
  functions: 'code',
  diffusion: 'sd',
  portable: 'sd',
  placement: 'sd',
  cover: 'sd',
  policy: 'sd',
  pressure: 'sd',
  capabilities: 'sd',
}
