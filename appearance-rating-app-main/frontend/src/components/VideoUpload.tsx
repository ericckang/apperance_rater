import React, { useState } from 'react';
import { useDropzone } from 'react-dropzone';
import './VideoUpload.css';

interface VideoUploadProps {
  onClose: () => void;
  onVideoUploaded: (file: File) => void;
}

const VideoUpload: React.FC<VideoUploadProps> = ({
  onClose,
  onVideoUploaded
}) => {
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const onDrop = (acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (file) {
      // Validate file type
      const validTypes = ['video/mp4', 'video/webm', 'video/avi', 'video/mov', 'video/mkv'];
      if (!validTypes.includes(file.type)) {
        setError('Please upload a valid video file (MP4, WebM, AVI, MOV, MKV)');
        return;
      }

      // Validate file size (max 50MB)
      const maxSize = 50 * 1024 * 1024; // 50MB
      if (file.size > maxSize) {
        setError('File size must be less than 50MB');
        return;
      }

      setUploadedFile(file);
      setError(null);
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'video/*': ['.mp4', '.webm', '.avi', '.mov', '.mkv']
    },
    multiple: false
  });

  const handleAnalyze = async () => {
    if (uploadedFile) {
      setIsAnalyzing(true);
      try {
        await onVideoUploaded(uploadedFile);
      } catch (error) {
        console.error('Analysis error:', error);
        setIsAnalyzing(false);
      }
    }
  };

  const handleCancel = () => {
    setUploadedFile(null);
    setError(null);
    setIsAnalyzing(false);
    onClose();
  };

  const LoadingSpinner = () => (
    <div className="loading-spinner">
      <div className="spinner"></div>
      <span>Analyzing...</span>
    </div>
  );

  return (
    <div className="modal-overlay">
      <div className="modal-content">
        <div className="modal-header">
          <h2>Upload Video</h2>
          <button className="close-btn" onClick={handleCancel}>×</button>
        </div>

        <div className="upload-container">
          <div 
            {...getRootProps()} 
            className={`dropzone ${isDragActive ? 'active' : ''} ${uploadedFile ? 'has-file' : ''}`}
          >
            <input {...getInputProps()} />
            
            {uploadedFile ? (
              <div className="file-info">
                <div className="file-icon">📹</div>
                <div className="file-details">
                  <h3>{uploadedFile.name}</h3>
                  <p>{(uploadedFile.size / (1024 * 1024)).toFixed(2)} MB</p>
                </div>
              </div>
            ) : (
              <div className="dropzone-content">
                <div className="upload-icon">📁</div>
                <h3>Drop your video here</h3>
                <p>or click to browse</p>
                <div className="supported-formats">
                  <small>Supported: MP4, WebM, AVI, MOV, MKV</small>
                </div>
              </div>
            )}
          </div>

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}

          <div className="requirements">
            <h4>Video Requirements:</h4>
            <ul>
              <li>Duration: 5-20 seconds recommended</li>
              <li>Size: Maximum 50MB</li>
              <li>Format: MP4, WebM, AVI, MOV, or MKV</li>
              <li>Content: Clear view of face(s)</li>
            </ul>
          </div>
        </div>

        <div className="modal-footer">
          <div className="controls">
            {uploadedFile ? (
              <button 
                className="btn btn-primary"
                onClick={handleAnalyze}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? <LoadingSpinner /> : 'Analyze Video'}
              </button>
            ) : (
              <button 
                className="btn btn-secondary"
                onClick={handleCancel}
              >
                Cancel
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default VideoUpload;
