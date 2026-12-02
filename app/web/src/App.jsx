import PatientForm from './components/PatientForm.jsx'
import { Hero, PredictionFeedback, SideColumn, SiteFooter, SiteHeader } from './components/PageSections.jsx'
import useApiStatus from './hooks/useApiStatus.js'
import usePrediction from './hooks/usePrediction.js'

export default function App() {
  const apiStatus = useApiStatus()
  const { form, requestStatus, result, error, feedbackRef, handleChange, handleSubmit } = usePrediction()

  return (
    <div className="site-shell">
      <SiteHeader apiStatus={apiStatus} />

      <main>
        <Hero />

        <div className="content-layout">
          <PatientForm
            form={form}
            onChange={handleChange}
            onSubmit={handleSubmit}
            requestStatus={requestStatus}
          />
          <SideColumn />
        </div>

        <PredictionFeedback
          requestStatus={requestStatus}
          result={result}
          error={error}
          feedbackRef={feedbackRef}
        />
      </main>

      <SiteFooter />
    </div>
  )
}
