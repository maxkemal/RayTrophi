// Resolves the local upstream checkout (fetch_upstream.py) for the reference scripts.
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

export const repo = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
export const fixtures = join(repo, 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href
export const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})
