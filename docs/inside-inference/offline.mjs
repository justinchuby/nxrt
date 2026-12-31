// Assemble an additional file:// presentation from the single Vite entry.
import { readFileSync, writeFileSync } from 'node:fs'
const read = (file) => readFileSync(file, 'utf8')
const licenses = ['three', 'lucide', '@fontsource-variable/inter', '@fontsource/ibm-plex-mono']
  .map((name) => name + '\n' + read('node_modules/' + name + '/LICENSE'))
  .join('\n\n')
const html = read('dist/index.html')
  .replace(
    /<script [^>]*src="([^"]+)"[^>]*><\/script>/,
    (_, path) =>
      '<script type="module">' +
      read('dist/' + path).replaceAll('</script', '<\\/script') +
      '</script>',
  )
  .replace(
    /<link rel="stylesheet" [^>]*href="([^"]+)"[^>]*>/,
    (_, path) => '<style>' + read('dist/' + path) + '</style>',
  )
  .replace(
    '</body>',
    () =>
      '<pre hidden>' + licenses.replaceAll('&', '&amp;').replaceAll('<', '&lt;') + '</pre></body>',
  )
if (html.includes('./assets/'))
  throw Error(
    'Offline deck still references external Vite assets. Check CSS, scripts and font inlining.',
  )
writeFileSync('dist/Inside-Inference.html', html)
writeFileSync('dist/NOTICES.txt', licenses)
