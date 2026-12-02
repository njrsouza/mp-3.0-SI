import React from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import '@fontsource/inter/800.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/600.css';
import './estilos.css';
import { Apresentacao } from './slides/index.jsx';

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Apresentacao />
  </React.StrictMode>
);
