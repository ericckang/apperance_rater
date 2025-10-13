import React, { useState, useRef, useCallback, useEffect, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import Webcam from 'react-webcam';
import Notification from './Notification';
import { videoAnalysisAPI } from '../services/api';
import './VideoRecordingPage.css';

const VideoRecordingPage: React.FC = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [currentStep, setCurrentStep] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [recordedVideo, setRecordedVideo] = useState<string | null>(null);
  const [showNotification, setShowNotification] = useState(false);
  const [notificationText, setNotificationText] = useState('');
  const [isComplete, setIsComplete] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  
  const webcamRef = useRef<Webcam>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordingIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const stepIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const navigate = useNavigate();

  const steps = useMemo(() => [
    "Look straight at the camera",
    "Turn your head to the left",
    "Turn your head to the right", 
    "Look up",
    "Look down"
  ], []);

  const showStepNotification = useCallback((stepIndex: number) => {
    if (stepIndex < steps.length) {
      setNotificationText(steps[stepIndex]);
      setShowNotification(true);
      
      // Hide notification after 2 seconds
      setTimeout(() => {
        setShowNotification(false);
      }, 2000);
    }
  }, [steps]);

  const stopRecording = useCallback(() => {
    console.log('stopRecording called, isRecording:', isRecording);
    
    // Clear intervals first
    if (recordingIntervalRef.current) {
      clearInterval(recordingIntervalRef.current);
      recordingIntervalRef.current = null;
    }
    if (stepIntervalRef.current) {
      clearInterval(stepIntervalRef.current);
      stepIntervalRef.current = null;
    }
    
    // Stop media recorder if it exists
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      console.log('Stopping media recorder...');
      mediaRecorderRef.current.stop();
    }
    
    setIsRecording(false);
  }, [isRecording]);

  const startRecording = useCallback(() => {
    if (!webcamRef.current) return;

    const stream = webcamRef.current.video?.srcObject as MediaStream;
    if (!stream) {
      setError('Unable to access camera');
      return;
    }

    try {
      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: 'video/webm;codecs=vp9'
      });
      
      mediaRecorderRef.current = mediaRecorder;
      recordedChunksRef.current = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordedChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const videoBlob = new Blob(recordedChunksRef.current, {
          type: 'video/webm'
        });
        console.log('Video blob size:', videoBlob.size, 'bytes');
        
        // Convert blob to data URL for persistence
        const reader = new FileReader();
        reader.onload = () => {
          const dataUrl = reader.result as string;
          console.log('Created data URL for video');
          
          // Store the data URL in sessionStorage for persistence across navigation
          sessionStorage.setItem('recordedVideoData', dataUrl);
          sessionStorage.setItem('recordedVideoType', 'video/webm');
          console.log('Stored video data URL in sessionStorage');
          
          // Use data URL directly instead of blob URL
          setRecordedVideo(dataUrl);
          setIsComplete(true);
          
          // Show completion notification
          setNotificationText('Video recording complete!');
          setShowNotification(true);
          setTimeout(() => {
            setShowNotification(false);
          }, 3000);
        };
        reader.readAsDataURL(videoBlob);
      };

      mediaRecorder.start();
      setIsRecording(true);
      setRecordingTime(0);
      setCurrentStep(0);
      setIsComplete(false);
      setRecordedVideo(null);

      // Show first instruction immediately
      showStepNotification(0);

      // Clear any existing intervals first
      if (recordingIntervalRef.current) {
        clearInterval(recordingIntervalRef.current);
      }
      if (stepIntervalRef.current) {
        clearInterval(stepIntervalRef.current);
      }

      // Start countdown timer - stop after exactly 10 seconds
      recordingIntervalRef.current = setInterval(() => {
        setRecordingTime(prev => {
          const newTime = prev + 1;
          console.log('Timer tick:', newTime, 'seconds');
          if (newTime >= 11) {
            console.log('10 seconds reached, calling stopRecording...');
            stopRecording();
            return 11;
          }
          return newTime;
        });
      }, 1000);

      // Auto-advance steps every 2 seconds
      stepIntervalRef.current = setInterval(() => {
        setCurrentStep(prev => {
          const nextStep = prev + 1;
          if (nextStep < steps.length) {
            showStepNotification(nextStep);
            return nextStep;
          }
          return prev;
        });
      }, 2000);

    } catch (err) {
      setError('Failed to start recording');
      console.error('Recording error:', err);
    }
  }, [showStepNotification, steps.length, stopRecording]);

  const handleAnalyzeVideo = async () => {
    if (!recordedVideo) {
      setError('No video to analyze');
      return;
    }

    try {
      setIsAnalyzing(true);
      setError(null);

      console.log('Starting analysis with video data URL:', recordedVideo);

      // Convert data URL back to blob for API call
      const response = await fetch(recordedVideo);
      const videoBlob = await response.blob();
      console.log('Fetched video blob size:', videoBlob.size, 'bytes');

      // Call the API
      const result = await videoAnalysisAPI.analyzeVideoBlob(videoBlob, 'recorded-video.webm');
      console.log('Analysis result:', result.parsed_json);
      console.log('Token usage:', result.input_tokens, result.output_tokens);
      console.log('Passing video data URL to analysis page:', recordedVideo);

      if (result.success) {
        navigate('/analysis', {
          state: { 
            analysisResult: result.parsed_json,
            input_tokens: result.input_tokens,
            output_tokens: result.output_tokens,
            videoUrl: recordedVideo
          }
        });
      } else {
        setError(result.error || 'Analysis failed');
      }
    } catch (error: any) {
      console.error('Analysis error:', error);
      setError(error.response?.data?.detail || 'Failed to analyze video. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRetakeVideo = () => {
    setRecordedVideo(null);
    setIsComplete(false);
    setCurrentStep(0);
    setRecordingTime(0);
    setError(null);
    if (recordedVideo) {
      URL.revokeObjectURL(recordedVideo);
    }
  };

  const handleUserMediaError = (error: string | DOMException) => {
    console.error('Camera error:', error);
    setError('Unable to access camera. Please check permissions.');
  };

  const handleBackToHome = () => {
    navigate('/');
  };

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (recordedVideo) {
        URL.revokeObjectURL(recordedVideo);
      }
      if (recordingIntervalRef.current) {
        clearInterval(recordingIntervalRef.current);
      }
      if (stepIntervalRef.current) {
        clearInterval(stepIntervalRef.current);
      }
    };
  }, [recordedVideo]);

  return (
    <div className="video-recording-page">
      <div className="page-header">
        <button className="btn btn-back btn-white" onClick={handleBackToHome}>
          Back to Home
        </button>
        <h1 className="page-title">Record Your Video</h1>
      </div>

      <div className="recording-container">
        <div className="webcam-section">
          <div className="webcam-container">
            <Webcam
              ref={webcamRef}
              audio={false}
              width={800}
              height={600}
              onUserMediaError={handleUserMediaError}
              className="webcam"
            />
            
            {isRecording && (
              <div className="recording-overlay">
                <div className="recording-indicator">
                  <div className="recording-dot"></div>
                  <span>REC</span>
                </div>
                 <div className="countdown">
                   {10 - recordingTime}s remaining
                 </div>
              </div>
            )}

            {recordedVideo && (
              <div className="video-playback">
                <video
                  src={recordedVideo}
                  controls
                  width={800}
                  height={600}
                  className="recorded-video"
                />
              </div>
            )}
          </div>
        </div>

        <div className="controls-section">
          <div className="instructions-panel">
            <h3>Instructions</h3>
            <div className="step-indicator">
              Step {currentStep + 1} of {steps.length}
            </div>
            
            <div className="step-list">
              {steps.map((step, index) => (
                <div 
                  key={index}
                  className={`step-item ${index === currentStep ? 'active' : ''} ${index < currentStep ? 'completed' : ''}`}
                >
                  {index < currentStep ? '✓' : index + 1}. {step}
                </div>
              ))}
            </div>
          </div>

          <div className="action-buttons">
            {error && (
              <div className="error-message">
                {error}
              </div>
            )}
            
            {!isComplete ? (
              <>
                {!isRecording ? (
                  <button 
                    className="btn btn-primary btn-large"
                    onClick={startRecording}
                    disabled={!!error}
                  >
                    Start Recording
                  </button>
                ) : (
                  <button 
                    className="btn btn-danger btn-large"
                    onClick={stopRecording}
                  >
                    Stop Recording
                  </button>
                )}
              </>
            ) : (
              <div className="completion-actions">
                <button 
                  className="btn btn-primary btn-large"
                  onClick={handleAnalyzeVideo}
                  disabled={isAnalyzing}
                >
                  {isAnalyzing ? 'Analyzing...' : 'Analyze Video'}
                </button>
                <button 
                  className="btn btn-secondary"
                  onClick={handleRetakeVideo}
                  disabled={isAnalyzing}
                >
                  Retake Video
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {showNotification && (
        <Notification text={notificationText} />
      )}
    </div>
  );
};

export default VideoRecordingPage;
