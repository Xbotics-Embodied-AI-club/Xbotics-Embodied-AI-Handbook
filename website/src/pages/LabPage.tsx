import { Link, useParams } from 'react-router-dom';
import { getLab } from '../data/course';
import { ArmLab } from '../experiments/arm/ArmLab';
import { PdLab } from '../experiments/pd/PdLab';
import { ImitationLab } from '../experiments/imitation/ImitationLab';
import { ReplayLab } from '../experiments/replay/ReplayLab';
import { AgentLab } from '../experiments/agent/AgentLab';
import { NavLab } from '../experiments/nav/NavLab';

const map = {
  arm: ArmLab,
  pd: PdLab,
  imitation: ImitationLab,
  replay: ReplayLab,
  agent: AgentLab,
  nav: NavLab,
} as const;

export function LabPage() {
  const { labId = '' } = useParams();
  const lab = getLab(labId);
  const View = map[labId as keyof typeof map];

  if (!lab || !View) {
    return (
      <div className="box">
        <p>未找到该实验。</p>
        <Link className="btn" to="/labs">
          返回实验室
        </Link>
      </div>
    );
  }

  return <View />;
}
