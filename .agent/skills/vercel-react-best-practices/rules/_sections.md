# Sections

Filtered sections applicable to this Vite + React 19 desktop SPA (Next.js/SSR/RSC/SWR/localStorage rules removed).

---

## 1. Eliminating Waterfalls (async)

**Impact:** CRITICAL  
**Description:** Sequential awaits add avoidable latency. Parallelize independent async work and defer awaits until needed.

## 2. Bundle Size Optimization (bundle)

**Impact:** CRITICAL  
**Description:** Keeping the bundle lean improves startup time, dev boot, and HMR.

## 3. Client-Side Event Performance (client)

**Impact:** MEDIUM  
**Description:** Keep scroll and input event handling non-blocking.

## 4. Re-render Optimization (rerender)

**Impact:** MEDIUM  
**Description:** Reducing unnecessary re-renders minimizes wasted computation and keeps the UI responsive.

## 5. Rendering Performance (rendering)

**Impact:** MEDIUM  
**Description:** Optimizing the rendering process reduces the work the browser needs to do.

## 6. JavaScript Performance (js)

**Impact:** LOW-MEDIUM  
**Description:** Micro-optimizations for hot paths can add up to meaningful improvements.

## 7. Advanced Patterns (advanced)

**Impact:** LOW  
**Description:** Advanced React hook and initialization patterns for specific cases that require careful implementation.
