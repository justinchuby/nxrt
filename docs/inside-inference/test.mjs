import { chromium } from 'playwright-core'
import { mkdirSync, readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'
import { slides, readings } from './atlas.js'
import { diffuse } from './diffusion.js'
mkdirSync('shots', { recursive: true })
const ref = JSON.parse(
  readFileSync('../../tests/fixtures/comfyui_workflows/txt2img_sd15/reference.json'),
)
for (const [i, key] of [
  [4, 'latent'],
  [5, 'image'],
]) {
  const x = diffuse()[i]
  assert.equal(x.length, ref[key].length)
  const error = Math.max(...x.map((n, j) => Math.abs(n - ref[key][j])))
  console.log(key, 'max error', error)
  assert.ok(error < ref.tolerance)
}
assert.equal(new Set(slides.map((s) => s.id)).size, slides.length)
assert.equal(new Set(slides.map((s) => s.chapter)).size, 16)
for (const path of Object.values(readings)) assert.ok(path.every(Boolean))
for (const s of slides)
  for (const k of [
    'chapter',
    'id',
    'title',
    'lead',
    'why',
    'trace',
    'code',
    'proof',
    'status',
    'source',
  ])
    assert.ok(s[k], s.id + ' ' + k)
let browser
try {
  browser = await chromium.launch({
    channel: 'chrome',
    args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
  })
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
    offline: true,
  })
  const errors = []
  page.on('pageerror', (e) => {
    errors.push(e)
    console.log(e)
  })
  page.on('console', (m) => {
    if (m.type() === 'error') {
      errors.push(m.text())
      console.log(m.text())
    }
  })
  await page.goto(pathToFileURL('dist/Inside-Inference.html').href + '#/inside/0')
  await page.waitForSelector('canvas', { timeout: 8000 })
  const shot = async (id) => {
    await page.waitForTimeout(220)
    await page.screenshot({ path: 'shots/' + id + '.png' })
  }
  const go = async (id) => {
    await page.evaluate((id) => (location.hash = '/' + id), id)
    await page.waitForFunction(
      (t) => document.querySelector('article h1').textContent === t,
      slides.find((s) => s.id === id.split('/')[0]).title,
    )
  }
  await shot('inside')
  await page.keyboard.press('ArrowRight')
  await shot('feasible')
  await page.keyboard.press('ArrowLeft')
  await page.click('#index')
  await page.fill('#find', 'paged attention')
  await page.click('#results [data-go="pages"]')
  await shot('pages')
  await page.click('#switchMode')
  await shot('contract')
  await page.click('#switchMode')
  await page.click('#lab button:nth-child(2)')
  assert.match(await page.innerText('#lab output'), /slot 0/)
  await page.keyboard.press('n')
  assert.ok(await page.isVisible('dialog'))
  await page.keyboard.press('Escape')
  await page.keyboard.press('p')
  assert.equal(await page.getAttribute('#play', 'aria-label'), 'Pause presentation')
  await page.keyboard.press('p')
  for (const id of [
    'diffusion/2',
    'placement/1',
    'ep',
    'offload',
    'bindings',
    'layout/1',
    'batching/1',
    'speculate/1',
    'architecture',
    'parallel/1',
    'fusion',
    'capabilities',
  ]) {
    await go(id)
    await shot(id.replace('/', '-'))
  }
  for (const size of [
    { width: 390, height: 844 },
    { width: 1280, height: 720 },
  ]) {
    await page.setViewportSize(size)
    if (size.width === 390) {
      await go('inside')
      await shot('mobile')
      await go('pages')
      await shot('mobile-pages')
    }
    if (!process.env.QUICK) {
      let count = 0
      for (const s of slides) {
        await go(s.id)
        const check = await page.evaluate(() => {
          const results = []
          let height = 0
          for (const k of [...document.querySelectorAll('[data-choice]')].map(
            (e) => e.dataset.choice,
          )) {
            document.querySelector('[data-choice="' + k + '"]').click()
            results.push(document.querySelector('#explain').textContent)
            height = Math.max(height, document.body.scrollHeight)
          }
          return { results, width: document.body.scrollWidth, height }
        })
        assert.deepEqual(
          check.results,
          s.trace.map((t) => t[1]),
          s.id,
        )
        assert.ok(check.width <= size.width, s.id + ' ' + check.width)
        if (size.width > 900 && check.height > size.height + 1)
          console.log('scroll', s.id, check.height)
        count += check.results.length
      }
      console.log(size.width, count, 'reading steps')
    }
  }
  await go('capabilities')
  await page.click('[data-offer="12"]')
  assert.match(await page.innerText('#paper'), /dynamic extent/)
  await go('pages')
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.mouse.move(880, 330)
  await page.mouse.down()
  await page.mouse.move(950, 390, { steps: 4 })
  await page.mouse.up()
  await page.click('#reset')
  await page.click('#index')
  await page.click('[data-deck="1"]')
  await page.keyboard.press('PageDown')
  assert.match(page.url(), /inside\/1\/1$/)
  await page.keyboard.press('ArrowRight')
  assert.match(page.url(), /purpose\/0\/1$/)
  await page.waitForTimeout(400)
  assert.deepEqual(errors, [])
  console.log('Offline Chrome checks passed')
} finally {
  await browser?.close()
}
