import { lazy, Suspense, useEffect, useState } from 'react'
import {
  Activity, ChevronLeft, ChevronRight, ClipboardList, Cpu, FlaskConical, GitCompareArrows,
  LayoutDashboard, Menu, Moon, ScanLine, Sun, X,
} from 'lucide-react'
import { modelLabel, useResource, type Readiness } from './api'
import { DashboardPage, HistoryPage, ModelPage } from './pages'
import { InspectionPage, SavedInspection } from './inspection'
import { Pending } from './components'

const ResearchPage = lazy(() => import('./research').then(module => ({ default: module.ResearchPage })))

const workspace = [
  { route: 'dashboard', name: 'Dashboard', icon: LayoutDashboard },
  { route: 'inspect', name: 'Surface inspection', icon: ScanLine },
  { route: 'compare', name: 'Model comparison', icon: GitCompareArrows },
  { route: 'lab', name: 'Illumination lab', icon: FlaskConical },
  { route: 'history', name: 'Inspection history', icon: ClipboardList },
]
const references = [
  { route: 'research', name: 'Research analytics', icon: Activity },
  { route: 'models', name: 'Model information', icon: Cpu },
]
const getRoute = () => window.location.hash.replace(/^#\/?/, '').split('/')

export default function App() {
  const [route, setRoute] = useState(getRoute)
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [theme, setTheme] = useState(() => localStorage.getItem('inspectai-theme') === 'light' ? 'light' : 'dark')
  const [revision, refresh] = useState(0)
  const { data: readiness, error: offline, loading } = useResource<Readiness>('/ready', 0, 15_000)
  const ready = readiness?.ready === true
  const status = ready ? 'Model ready' : loading ? 'Connecting' : offline ? 'API offline' : 'Model unavailable'
  const entry = [...workspace, ...references].find(item => item.route === route[0]) || workspace[0]

  useEffect(() => {
    const change = () => { setRoute(getRoute()); setMobileOpen(false); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('inspectai-theme', theme)
  }, [theme])

  function nav(items: typeof workspace) {
    return items.map(item => <a href={'#/' + item.route} key={item.route} title={collapsed ? item.name : undefined}
      aria-label={item.name} aria-current={entry.route === item.route ? 'page' : undefined}
      className={'nav-item ' + (entry.route === item.route ? 'active' : '')}>
      <item.icon size={18} /><span>{item.name}</span>
    </a>)
  }

  function page() {
    switch (entry.route) {
      case 'inspect': case 'compare': case 'lab':
        return <InspectionPage key={entry.route} mode={entry.route} ready={ready} uploadLimit={readiness?.upload_bytes}
          changed={() => refresh(value => value + 1)} />
      case 'history': return route[1] ? <SavedInspection id={route[1]} /> : <HistoryPage revision={revision} />
      case 'research': return <ResearchPage />
      case 'models': return <ModelPage />
      default: return <DashboardPage readiness={readiness} revision={revision} />
    }
  }

  return <div className={'app-shell ' + (collapsed ? 'is-collapsed ' : '') + (mobileOpen ? 'mobile-open' : '')}>
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip navigation</a>
    {mobileOpen && <button type="button" className="nav-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
    <aside className="sidebar">
      <div className="brand-row"><a className="brand" href="#/dashboard" aria-label="InspectAI dashboard">
        <span className="brand-mark"><ScanLine size={22} /></span>
        <span className="brand-text"><strong>Inspect<span>AI</span></strong><small>Surface intelligence</small></span></a>
        <button className="icon-button close-nav" aria-label="Close navigation" onClick={() => setMobileOpen(false)}><X size={20} /></button>
      </div>
      <nav aria-label="Main navigation">
        <div className="nav-group"><p>Workspace</p>{nav(workspace)}</div>
        <div className="nav-group"><p>Research &amp; models</p>{nav(references)}</div>
      </nav>
      <div className="sidebar-bottom">
        <div className="engine"><span className={'status-dot ' + (ready ? 'healthy' : loading ? '' : 'unknown')} />
          <div><strong>{status}</strong><small>{readiness ? modelLabel[readiness.model] + ' · CPU' : 'Local inference engine'}</small></div></div>
        <button className="collapse-button" onClick={() => setCollapsed(value => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}<span>Collapse sidebar</span>
        </button>
      </div>
    </aside>
    <div className="main-shell">
      <header className="topbar">
        <button type="button" className="icon-button menu-button" aria-label="Open navigation" aria-expanded={mobileOpen}
          onClick={() => setMobileOpen(value => !value)}><Menu size={21} /></button>
        <div className="breadcrumb"><span>Workspace</span><ChevronRight size={14} /><strong>{entry.name}</strong></div>
        <div className="top-actions"><span className="status-pill"><span className={'status-dot ' + (ready ? 'healthy' : 'unknown')} />{status}</span>
          <button className="icon-button" onClick={() => setTheme(value => value === 'dark' ? 'light' : 'dark')}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} title="Switch color theme">
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>
        </div>
      </header>
      <main className="content" id="main-content" tabIndex={-1}><Suspense fallback={<Pending />}>{page()}</Suspense></main>
      <footer className="footer"><span>InspectAI · Industrial Surface Intelligence</span><span>Local research prototype</span></footer>
    </div>
  </div>
}
