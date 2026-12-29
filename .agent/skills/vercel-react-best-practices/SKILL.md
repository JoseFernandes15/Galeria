---
name: vercel-react-best-practices
description: React performance optimization guidelines from Vercel Engineering, filtered for this Vite + React 19 desktop SPA (Next.js/SSR/RSC/SWR/localStorage rules removed). Use when writing, reviewing, or refactoring React components, hooks, rendering, or hot-path TypeScript/JavaScript code.
license: MIT
metadata:
  author: vercel
  version: "1.0.0-galeria-filtered"
---

# Vercel React Best Practices (Filtered for Galeria)

Performance optimization guide for React applications from Vercel Engineering, filtered to the **47 rules across 7 categories** that apply to a Vite + React 19 Tauri desktop SPA. Rules specific to Next.js, SSR/RSC, Server Actions, SWR, hydration, external script tags, and browser `localStorage`/cookies were removed.

## When to Apply

Reference these guidelines when:
- Writing or refactoring React components, hooks, and overlays
- Optimizing virtualized lists, search inputs, and re-render frequency
- Reviewing frontend performance and hot-path data transformations
- Organizing Vite bundle imports and lazy-loaded views

## Rule Categories by Priority

| Priority | Category | Impact | Prefix |
|----------|----------|--------|--------|
| 1 | Eliminating Waterfalls | CRITICAL | `async-` |
| 2 | Bundle Size Optimization | CRITICAL | `bundle-` |
| 3 | Client-Side Event Performance | MEDIUM | `client-` |
| 4 | Re-render Optimization | MEDIUM | `rerender-` |
| 5 | Rendering Performance | MEDIUM | `rendering-` |
| 6 | JavaScript Performance | LOW-MEDIUM | `js-` |
| 7 | Advanced Patterns | LOW | `advanced-` |

## Quick Reference

### 1. Eliminating Waterfalls (CRITICAL)

- `async-cheap-condition-before-await` - Check cheap sync conditions before awaiting async values
- `async-defer-await` - Move await into branches where actually used
- `async-parallel` - Use Promise.all() for independent operations

### 2. Bundle Size Optimization (CRITICAL)

- `bundle-barrel-imports` - Import directly, avoid barrel files
- `bundle-analyzable-paths` - Prefer statically analyzable import paths for Vite/Rollup
- `bundle-conditional` - Load modules only when feature is activated
- `bundle-preload` - Preload lazy chunks on hover/focus for perceived speed

### 3. Client-Side Event Performance (MEDIUM)

- `client-passive-event-listeners` - Use passive listeners for scroll/wheel/touch when not calling preventDefault

### 4. Re-render Optimization (MEDIUM)

- `rerender-defer-reads` - Don't subscribe to state only used in callbacks
- `rerender-memo` - Extract expensive work into memoized components
- `rerender-memo-with-default-value` - Hoist default non-primitive props on memoized components
- `rerender-dependencies` - Use primitive dependencies in effects
- `rerender-derived-state` - Subscribe to derived booleans, not raw continuous values
- `rerender-derived-state-no-effect` - Derive state during render, not in effects
- `rerender-functional-setstate` - Use functional setState for stable callbacks
- `rerender-lazy-state-init` - Pass function to useState for expensive initial values
- `rerender-simple-expression-in-memo` - Avoid useMemo for simple primitive expressions
- `rerender-split-combined-hooks` - Split hooks with independent dependencies
- `rerender-move-effect-to-event` - Put interaction logic in event handlers
- `rerender-transitions` - Use startTransition for non-urgent updates
- `rerender-use-deferred-value` - Defer expensive renders to keep input responsive
- `rerender-use-ref-transient-values` - Use refs for transient frequent values
- `rerender-no-inline-components` - Don't define components inside components

### 5. Rendering Performance (MEDIUM)

- `rendering-animate-svg-wrapper` - Animate div wrapper, not SVG element
- `rendering-content-visibility` - Use content-visibility for long non-virtualized lists
- `rendering-hoist-jsx` - Extract static JSX outside components
- `rendering-svg-precision` - Reduce SVG coordinate precision
- `rendering-activity` - Use Activity component for show/hide state preservation
- `rendering-conditional-render` - Use explicit ternary, not && for numeric conditionals
- `rendering-usetransition-loading` - Prefer useTransition for async pending states

### 6. JavaScript Performance (LOW-MEDIUM)

- `js-batch-dom-css` - Avoid layout thrashing; batch DOM reads/writes or use CSS classes
- `js-index-maps` - Build Map for repeated O(1) lookups
- `js-cache-property-access` - Cache object properties in hot loops
- `js-cache-function-results` - Cache repeated pure function results in module-level Map
- `js-combine-iterations` - Combine multiple filter/map passes into one loop
- `js-length-check-first` - Check array length before expensive comparison
- `js-early-exit` - Return early from functions
- `js-hoist-regexp` - Hoist or memoize RegExp creation outside renders/loops
- `js-min-max-loop` - Use single-pass loop for min/max instead of sort
- `js-set-map-lookups` - Use Set/Map for O(1) membership lookups
- `js-tosorted-immutable` - Use toSorted() instead of mutating sort()
- `js-flatmap-filter` - Use flatMap to map and filter in one pass
- `js-request-idle-callback` - Defer non-critical work to browser idle time

### 7. Advanced Patterns (LOW)

- `advanced-effect-event-deps` - Don't put useEffectEvent results in effect deps
- `advanced-event-handler-refs` - Keep event subscriptions stable with refs or useEffectEvent
- `advanced-init-once` - Initialize app-wide setup once per app load, not per mount
- `advanced-use-latest` - Use useEffectEvent for stable callback access inside effects

## How to Use

Read individual rule files in `rules/` for detailed explanations and code examples:

```
rules/rerender-derived-state-no-effect.md
rules/js-set-map-lookups.md
```

## Full Compiled Document

For the filtered guide with all 47 rules expanded: `REFERENCE.md`
