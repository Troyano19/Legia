
import { Route, Routes } from "react-router-dom";
import LandingPage from "./pages/LandingPage";
import Header from "./components/Header";

function App() {

  return (
    <div className="flex min-h-dvh flex-col">
      <a
        className="absolute left-[var(--gutter-left)] top-2 z-30 -translate-y-[200%] rounded-ui bg-accent px-4 py-2 font-semibold text-on-accent focus:translate-y-0"
        href="#main"
      >
        Saltar al contenido
      </a>
      <Header/>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<LandingPage/>}/>
        </Routes>
      </main>
    </div>
  )
}

export default App
