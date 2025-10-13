import React, { useEffect, useState } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import './AnalysisPage.css';

interface AnalysisResult {
  individuals: Array<{
    person_id: number;
    person_identifier: string;
    confidence_curve: number[];
    warmth_curve: number[];
    overall_attractiveness: number;
    final_confidence_score: number;
    final_warmth_score: number;
    smile_authenticity: number;
    eye_contact_rhythm: number;
    posture_dynamics: number;
    gesture_dynamics: number;
    skin_health: number;
    hair_health: number;
    fat_index: number;
    facial_harmony: number;
    jawline_quality: number;
    lips_shape: number;
    nose_balance: number;
    eye_area: number;
    overall_fitness_presence: number;
    improvement_notes: string;
    detected_ethnicity: string;
  }>;
  group_metrics: {
    synergy_score: number | null;
  };
  overall_summary: string;
}

const AnalysisPage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const [selectedPersonId, setSelectedPersonId] = useState<number | null>(null);
  
  console.log('Analysis page location state:', location.state);
  const analysisResult: AnalysisResult | null = location.state?.analysisResult;
  const input_tokens = location.state?.input_tokens;
  const output_tokens = location.state?.output_tokens;
  let videoUrl = location.state?.videoUrl;
  
  // console.log('Video URL received:', videoUrl);
  
  // Check if we have stored video data URL and use it if no URL was passed
  const storedVideoData = sessionStorage.getItem('recordedVideoData');
  const storedUploadedVideoData = sessionStorage.getItem('uploadedVideoData');
  
  if (!videoUrl && storedVideoData) {
    console.log('Using stored recorded video data URL from sessionStorage');
    videoUrl = storedVideoData;
  } else if (!videoUrl && storedUploadedVideoData) {
    console.log('Using stored uploaded video data URL from sessionStorage');
    videoUrl = storedUploadedVideoData;
  }

  // Set first person as selected by default
  useEffect(() => {
    if (analysisResult && analysisResult.individuals.length > 0 && selectedPersonId === null) {
      setSelectedPersonId(analysisResult.individuals[0].person_id);
    }
  }, [analysisResult, selectedPersonId]);

  // Clean up sessionStorage when component unmounts
  useEffect(() => {
    return () => {
      // Only clean up if we're navigating away from analysis page
      const currentPath = window.location.pathname;
      if (currentPath !== '/analysis') {
        sessionStorage.removeItem('recordedVideoData');
        sessionStorage.removeItem('uploadedVideoData');
        console.log('Cleaned up video data from sessionStorage');
      }
    };
  }, []);

  if (!analysisResult) {
    return (
      <div className="analysis-page">
        <div className="container">
          <header className="header">
            <button 
              className="btn btn-back"
              onClick={() => navigate('/')}
            >
              ← Back to Home
            </button>
            <h1 className="title">Analysis Results</h1>
          </header>
          <div className="analysis-content">
            <div className="error-state">
              <h2>No Analysis Data</h2>
              <p>No analysis results found. Please record or upload a video first.</p>
              <button 
                className="btn btn-primary"
                onClick={() => navigate('/')}
              >
                Go Back to Home
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Helper function to calculate average across all individuals for overall score
  const calculateAverage = (getValue: (person: any) => number): number => {
    const sum = analysisResult.individuals.reduce((acc, person) => acc + getValue(person), 0);
    return sum / analysisResult.individuals.length;
  };

  // Calculate overall attractiveness average for the main score display
  const overallAttractivenessAverage = calculateAverage(person => person.overall_attractiveness);

  // Get the currently selected person
  const selectedPerson = analysisResult.individuals.find(person => person.person_id === selectedPersonId);

  // Handle person selection
  const handlePersonSelect = (personId: number) => {
    setSelectedPersonId(personId);
  };



  return (
    <div className="analysis-page">
      <div className="container">
        <header className="header">
          <button 
            className="btn btn-back"
            onClick={() => navigate('/')}
          >
            ← Back to Home
          </button>
          <h1 className="title">Analysis Results</h1>
        </header>

        {/* Overall Score - Top Section */}
            <div className="overall-score">
              <h2>Overall Attractiveness Score</h2>
              <div className="score-circle">
            <span className="score-number">{(overallAttractivenessAverage * 10).toFixed(1)}</span>
                <span className="score-label">/ 10</span>
              </div>
              <p className="score-description">
                Based on confidence, warmth, and facial features
              </p>
              <p className="individuals-count">
                Analysis based on {analysisResult.individuals.length} individual{analysisResult.individuals.length !== 1 ? 's' : ''} detected
              </p>
            </div>
            {/* Person Selection */}
            <div className="person-tabs">
              <h3>Select Person</h3>
              <div className="tabs-container">
                {analysisResult.individuals.map((person, index) => (
                  <button
                    key={person.person_id}
                    className={`person-tab ${selectedPersonId === person.person_id ? 'active' : ''}`}
                    onClick={() => handlePersonSelect(person.person_id)}
                  >
                    <div className="tab-header">
                      <div className="tab-number">#{index + 1}</div>
                      <div className="tab-score">{(person.overall_attractiveness * 10).toFixed(1)}</div>
                    </div>
                    <div className="tab-identifier">{person.person_identifier}</div>
                  </button>
                ))}
              </div>
            </div>
            {/* Overall Summary */}
            {analysisResult.overall_summary && (
              <div className="overall-summary">
                <h3>Overall Analysis Summary</h3>
                <div className="summary-content">
                  <p>{analysisResult.overall_summary}</p>
                </div>
              </div>
            )}
        <div className="split-layout">
          {/* Left Side - Video */}
          <div className="video-section">
            {videoUrl && (
              <>
                <h3>Your Video</h3>
                <video
                  src={videoUrl}
                  controls
                  className="analysis-video"
                  onError={(e) => {
                    console.error('Video load error:', e);
                    console.error('Video src:', videoUrl);
                  }}
                  onLoadStart={() => {
                    // console.log('Video loading started:', videoUrl);
                  }}
                  onCanPlay={() => {
                    // console.log('Video can play:', videoUrl);
                  }}
                />
                <p className="video-info">
                  Video: {videoUrl?.startsWith('data:') ? 
                    (storedVideoData ? 'Recorded Video (Data URL)' : 'Uploaded Video (Data URL)') : 
                    videoUrl}
                </p>
              </>
            )}
          </div>

          {/* Right Side - Person Tabs and Stats */}
          <div className="stats-section">

            {/* Person Tabs */}
            

            {/* Selected Person Stats */}
            {selectedPerson && (
              <div className="person-stats">
                <div className="person-header">
                  <h3>Individual Analysis</h3>
                  <p className="person-identifier">{selectedPerson.person_identifier}</p>
                  {selectedPerson.detected_ethnicity && (
                    <p className="person-ethnicity">Detected: {selectedPerson.detected_ethnicity}</p>
                  )}
                </div>

                {/* Individual Overall Score */}
                <div className="individual-score">
                  <h4>Overall Attractiveness</h4>
                  <div className="score-circle small">
                    <span className="score-number">{(selectedPerson.overall_attractiveness * 10).toFixed(1)}</span>
                    <span className="score-label">/ 10</span>
                  </div>
                </div>

                {/* Individual Detailed Metrics */}
            <div className="metrics-section">
                  <h4>Detailed Analysis</h4>
              
              <div className="metrics-grid">
                <div className="metric-card">
                      <h5>Confidence Score</h5>
                      <div className="metric-value">{Math.round(selectedPerson.final_confidence_score * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.final_confidence_score * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Warmth Score</h5>
                      <div className="metric-value">{Math.round(selectedPerson.final_warmth_score * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.final_warmth_score * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Smile Authenticity</h5>
                      <div className="metric-value">{Math.round(selectedPerson.smile_authenticity * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.smile_authenticity * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Eye Contact Rhythm</h5>
                      <div className="metric-value">{Math.round(selectedPerson.eye_contact_rhythm * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.eye_contact_rhythm * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Posture Dynamics</h5>
                      <div className="metric-value">{Math.round(selectedPerson.posture_dynamics * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.posture_dynamics * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Gesture Dynamics</h5>
                      <div className="metric-value">{Math.round(selectedPerson.gesture_dynamics * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.gesture_dynamics * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Skin Health</h5>
                      <div className="metric-value">{Math.round(selectedPerson.skin_health * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.skin_health * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Hair Health</h5>
                      <div className="metric-value">{Math.round(selectedPerson.hair_health * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.hair_health * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Facial Harmony</h5>
                      <div className="metric-value">{Math.round(selectedPerson.facial_harmony * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.facial_harmony * 100}%` }}
                    ></div>
                  </div>
                </div>

                <div className="metric-card">
                      <h5>Overall Fitness Presence</h5>
                      <div className="metric-value">{Math.round(selectedPerson.overall_fitness_presence * 100)}%</div>
                  <div className="metric-bar">
                    <div 
                      className="metric-fill" 
                          style={{ width: `${selectedPerson.overall_fitness_presence * 100}%` }}
                    ></div>
                  </div>
                </div>
              </div>
            </div>

                {/* Facial Analysis */}
                <div className="facial-features">
                  <h4>Facial Analysis</h4>
              <div className="features-grid">
                <div className="feature-item">
                  <span className="feature-label">Fat Index</span>
                      <span className="feature-value">{Math.round(selectedPerson.fat_index * 100)}%</span>
                </div>
                <div className="feature-item">
                  <span className="feature-label">Jawline Quality</span>
                      <span className="feature-value">{Math.round(selectedPerson.jawline_quality * 100)}%</span>
                </div>
                <div className="feature-item">
                  <span className="feature-label">Lips Shape</span>
                      <span className="feature-value">{Math.round(selectedPerson.lips_shape * 100)}%</span>
                </div>
                <div className="feature-item">
                  <span className="feature-label">Nose Balance</span>
                      <span className="feature-value">{Math.round(selectedPerson.nose_balance * 100)}%</span>
                </div>
                <div className="feature-item">
                  <span className="feature-label">Eye Area</span>
                      <span className="feature-value">{Math.round(selectedPerson.eye_area * 100)}%</span>
                </div>
                  </div>
                </div>


                {/* Improvement Notes */}
                <div className="improvement-notes">
                  <h4>Improvement Recommendations</h4>
                  <div className="notes-content">
                    <p>{selectedPerson.improvement_notes}</p>
                  </div>
                </div>
              </div>
            )}

            {/* Token Usage */}
            {input_tokens && output_tokens && (
              <div className="token-usage">
                <h3>Analysis Details</h3>
                <div className="usage-info">
                  <span>Input Tokens: {input_tokens?.toLocaleString()}</span>
                  <span>Output Tokens: {output_tokens?.toLocaleString()}</span>
                </div>
              </div>
            )}


          </div>
        </div>
            {/* Action Buttons */}
            <div className="action-buttons">
              <button 
                className="btn btn-primary"
                onClick={() => navigate('/record')}
              >
                Record Another Video
              </button>
              <button 
                className="btn btn-secondary"
                onClick={() => navigate('/')}
              >
                Back to Home
              </button>
        </div>
      </div>
    </div>
  );
};

export default AnalysisPage;
