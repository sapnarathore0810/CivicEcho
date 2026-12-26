import { StrictMode } from 'react'
import { Component } from 'react'
import type { ErrorInfo, ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

class ErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean }> {
  state = { hasError: false }

  static getDerivedStateFromError() {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('CivicEcho render failure', error, info.componentStack)
  }

  render() {
    if (this.state.hasError) {
      return (
        <main style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', background: '#f8fafc', padding: 24 }}>
          <section style={{ maxWidth: 560, background: 'white', border: '1px solid #e2e8f0', borderRadius: 18, padding: 32, textAlign: 'center' }}>
            <h1>CivicEcho hit a display issue</h1>
            <p>A page component failed to render. The rest of the application is still available.</p>
            <button onClick={() => window.location.reload()} style={{ border: 0, borderRadius: 10, background: '#2563eb', color: 'white', padding: '12px 18px', fontWeight: 700 }}>Reload page</button>
          </section>
        </main>
      )
    }
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary><App /></ErrorBoundary>
  </StrictMode>,
)
