import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import VideoUpload from './VideoUpload';
import { videoAnalysisAPI } from '../services/api';
import './HomePage.css';

const HomePage: React.FC = () => {
  const [showUploadModal, setShowUploadModal] = useState(false);
  const navigate = useNavigate();


  useEffect(() => {
    const callApis = async () => {
      try {
        // Call the getRoot API
        const rootResponse = await videoAnalysisAPI.getRoot();
        // setRootMessage(`Root API Response: ${JSON.stringify(rootResponse)}`);
        console.log('Root API response:', rootResponse);
        // Call the helloWorld API
        const helloWorld = await videoAnalysisAPI.helloWorld();
        // setHelloMessage(`Hello API Response: ${JSON.stringify(helloWorld)}`);
        console.log('Hello API response:', helloWorld);

      } catch (err) {
        console.log('API call failed:', err);
        // setError('Failed to connect to the backend API.');
      }
    };
    callApis();
  }, [])

  const handleVideoUploaded = async (file: File) => {
    try {
      // Create data URL from uploaded file for display on analysis page
      const reader = new FileReader();
      reader.onload = async () => {
        const dataUrl = reader.result as string;
        console.log('Created data URL for uploaded video');
        
        // Store the data URL in sessionStorage for persistence
        sessionStorage.setItem('uploadedVideoData', dataUrl);
        console.log('Stored uploaded video data URL in sessionStorage');
        
        try {
          // Call API
          const result = await videoAnalysisAPI.analyzeVideoFile(file);

          if (result.success) {
            setShowUploadModal(false);
            navigate('/analysis', {
              state: {
                analysisResult: result.parsed_json, 
                input_tokens: result.input_tokens,
                output_tokens: result.output_tokens,
                videoUrl: dataUrl,
              },
            });
          } else {
            console.error('Analysis failed:', result.parse_error);
            // Show error message
          }
        } catch (error: any) {
          console.error('Upload analysis error:', error);
          // Show error message
        }
      };
      reader.readAsDataURL(file);
    } catch (error: any) {
      console.error('Video processing error:', error);
      // Show error message
    }
  };


  const handleRecordVideo = () => {
    navigate('/record');
  };

  return (
    <div className="home-page">
      <div className="container">
        <header className="header">
          <h1 className="title">Video Analysis App</h1>
          <p className="subtitle">AI-powered facial attractiveness analysis</p>
        </header>

        <div className="action-buttons">
          <button 
            className="btn btn-primary"
            onClick={handleRecordVideo}
          >
            📹 Record Video
          </button>
          
          <button 
            className="btn btn-secondary"
            onClick={() => setShowUploadModal(true)}
          >
            📁 Upload Video
          </button>
        </div>

        <div className="features">
          <h2>Features</h2>
          <ul>
            <li>🎯 Comprehensive facial analysis</li>
            <li>📊 Detailed scoring metrics</li>
            <li>⏱️ Quick 10-second recording</li>
            <li>🔒 Privacy-first approach</li>
          </ul>
        </div>
      </div>

      {showUploadModal && (
        <VideoUpload
          onClose={() => setShowUploadModal(false)}
          onVideoUploaded={handleVideoUploaded}
        />
      )}
    </div>
  );
};

export default HomePage;
