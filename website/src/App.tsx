import { Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { HomePage } from './pages/HomePage';
import { RoutesPage } from './pages/RoutesPage';
import { CoursesPage } from './pages/CoursesPage';
import { LecturePage } from './pages/LecturePage';
import { LabsPage } from './pages/LabsPage';
import { LabPage } from './pages/LabPage';
import { ProjectsPage } from './pages/ProjectsPage';
import { CommunityPage } from './pages/CommunityPage';
import { GuidePage } from './pages/GuidePage';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<HomePage />} />
        <Route path="guide" element={<GuidePage />} />
        <Route path="routes" element={<RoutesPage />} />
        <Route path="courses" element={<CoursesPage />} />
        <Route path="courses/:id" element={<LecturePage />} />
        <Route path="labs" element={<LabsPage />} />
        <Route path="labs/:labId" element={<LabPage />} />
        <Route path="projects" element={<ProjectsPage />} />
        <Route path="community" element={<CommunityPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
