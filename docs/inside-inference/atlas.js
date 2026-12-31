import { philosophy, application, historyPages, resources } from './narrative.js'
import { model } from './model.js'
import { execution } from './execution.js'
import { deployment } from './deployment.js'
export const slides = [
  ...philosophy,
  ...model,
  ...application,
  ...historyPages,
  ...execution,
  ...resources,
  ...deployment,
]
export const chapters = [
  'The optimization problem',
  'Architecture as regularization',
  'Introducing NXRT',
  'Any model',
  'Model authoring',
  'Self-describing models',
  'Workflow execution',
  'Application architecture',
  'State management',
  'Placement',
  'Graph optimization',
  'Prepared execution',
  'Resource management',
  'Anywhere',
  'Beyond one device',
  'Putting it together',
]
export const parts = ['The philosophy', 'The model', 'The runtime', 'The deployment']
export const part = (k) => (k < 4 ? 0 : k < 8 ? 1 : k < 14 ? 2 : 3)
export const readings = {
  'Full edition': slides,
  Overview:
    'inside purpose architecture package generate diffusion pages placement fusion assistant evidence',
  'Runtime engineering':
    'architecture state pages handoff fork speculate portable capabilities probe placement cover pressure ep fusion lower kernel layout shapes replay lifetime schedule batching parallel offload prefetch',
  'Application development':
    'scope primitives music package bindings interfaces generate diffusion sdk host abi speech server assistant',
  'Agent engineering':
    'inside feasible objective contracts overfit loop state fork speculate budget agent evidence',
}
for (const [name, path] of Object.entries(readings))
  if (typeof path === 'string')
    readings[name] = path.split(' ').map((id) => slides.find((s) => s.id === id))
