import { parseDocument, LineCounter } from 'yaml'
import { diffuse } from './diffusion.js'

// The adapter expands these three examples only. Branch outcomes are a teaching
// scenario. Source coordinates come from parsed nodes, including function calls.
export function program(raw, key, limit) {
  const lines = new LineCounter()
  const doc = parseDocument(raw, { lineCounter: lines })
  if (doc.errors.length) throw doc.errors[0]
  const data = doc.toJS()
  const main = data.programs[data.default]
  const at = (path) => lines.linePos(doc.getIn(path, true).range[0]).line
  const names = Object.keys(data.components)
  const events = [],
    edges = [],
    producer = new Map()
  const group = (name) =>
    key === 'sd'
      ? ({ text_encoder: 0, denoiser: 1, vae_decoder: 2, guidance_combine: 3, solver_step: 4 }[
          name
        ] ?? 5)
      : key === 'ace'
        ? ({ text_tower: 0, token_policy: 3, window_gate: 4, dit_step: 5, audio_decoder: 2 }[
            name
          ] ?? 1)
        : name === 'decoder'
          ? 1
          : 2
  const labels =
    key === 'sd'
      ? ['Text encoder', 'Denoiser', 'VAE decoder', 'Guidance', 'Solver', 'Schedule + input']
      : key === 'ace'
        ? ['Text tower', 'Recurrent LM', 'Audio decoder', 'Token policy', 'Window gate', 'DiT']
        : ['', 'Decoder', 'Greedy', '', '', '']
  let progress = 0
  function walk(body, path, iteration = 0, aliases = {}) {
    body.forEach((entry, i) => {
      const op = Object.keys(entry)[0],
        item = entry[op],
        p = [...path, i, op]
      const line = at(p)
      if (op === 'call') {
        walk(
          data.functions[item.function].body,
          ['functions', item.function, 'body'],
          0,
          item.components,
        )
      } else if (op === 'loop') {
        if (item.setup) walk(item.setup, [...p, 'setup'])
        const count = main.constants?.[item.limit]?.fill ?? limit
        for (let k = 1; k <= count; k++) {
          for (const [name, value] of Object.entries(item.carry ?? {})) {
            const from = producer.get(k === 1 ? value.initial : value.next)
            if (from !== undefined) producer.set(name, from)
          }
          walk(
            item.body,
            [...p, 'body'],
            item.limit === 'package.dit_steps' ? iteration : k,
            aliases,
          )
        }
      } else if (op === 'branch') {
        const taken = item.when !== 'step.window_ready' || iteration % 4 === 0
        const branch = taken ? 'then' : 'else'
        walk(item[branch] ?? [], [...p, branch], iteration, aliases)
      } else if (op === 'invoke') {
        const alias = aliases[item.component],
          name = alias?.component ?? alias ?? item.component
        if (!names.includes(name))
          throw Error('Unbound teaching component ' + name + ' at line ' + line)
        const node = group(name)
        const inputs = Object.values(item.inputs ?? {}),
          outputs = Object.values(item.outputs ?? {})
        const sources = [
          ...new Set(
            inputs.map((n) => producer.get(n)).filter((x) => x !== undefined && x !== node),
          ),
        ]
        for (const src of sources)
          if (!edges.some(([a, b]) => a === src && b === node)) edges.push([src, node])
        outputs.forEach((n) => producer.set(n, node))
        if (name === 'solver_step' || name === 'decoder' || name === 'token_policy') progress++
        events.push({
          name,
          node,
          line: at([...p, 'component']),
          inputs,
          outputs,
          iteration,
          progress,
          sources,
        })
      } else if (op === 'emit') {
        events.push({
          name: 'emit ' + item.output,
          node: producer.get(item.value) ?? 2,
          line,
          inputs: [item.value].filter(Boolean),
          outputs: [item.output],
          iteration,
          progress,
          sources: [],
        })
      } else throw Error('Unsupported teaching instruction ' + op + ' at line ' + line)
    })
  }
  walk(main.body, ['programs', data.default, 'body'])
  const frames = key === 'sd' ? diffuse() : []
  // Approximate logical liveness by the next read before a redefinition.
  // Account separately for the example's cross-iteration latent carry.
  const checkpoints = events.map((e, i) => {
    const live = new Set(),
      seen = new Set()
    for (let j = 0; j <= i; j++) for (const output of events[j].outputs) seen.add(output)
    for (const later of events.slice(i + 1)) {
      for (const input of later.inputs) if (seen.has(input)) live.add(input)
      for (const output of later.outputs) seen.delete(output)
    }
    if (key === 'sd' && e.progress && i < events.length - 1) live.add('latent_state')
    return { ...e, live: [...live], committed: i === events.length - 1 }
  })
  return { raw, labels, events: checkpoints, edges, frames, key, limit, names }
}

// This extract is intentionally limited to the flat, single-output fixture.
// Tensor names, not the order in which nodes appeared, determine dependencies.
export function denoiserGraph(raw) {
  const nodes = [...raw.matchAll(/^  node \{([\s\S]*?)^  \}/gm)].map(([, body]) => ({
    op: body.match(/op_type: "(.*?)"/)[1],
    output: body.match(/output: "(.*?)"/)[1],
    inputs: [...body.matchAll(/input: "(.*?)"/g)].map((m) => m[1]),
  }))
  const edges = nodes.flatMap((n, i) =>
    n.inputs.map((t) => [nodes.findIndex((v) => v.output === t), i]).filter(([j]) => j >= 0),
  )
  if (nodes.length !== 7 || edges.length !== 6)
    throw Error('The SD teaching graph changed. Check the denoiser fixture and its layout.')
  return { nodes, edges }
}
