import {
  CalendarClock, ClipboardCheck, Inbox, LayoutDashboard, Send, ShieldCheck, Users,
} from 'lucide-react';

export const sections = ['Overview', 'Clients', 'Inbox', 'Renewals', 'Outbox', 'Data & quality', 'Evaluation'];

export const subtitles = {
  Overview: 'A clear view of your next conversation.', Clients: 'Understand the client before making a proposal.',
  Inbox: 'From a client message to an evidence-backed response.', Renewals: 'Plan the next contact before a policy expires.',
  Outbox: 'Approved messages, ready for the demonstration.', 'Data & quality': 'Keep source records reliable and traceable.',
  Evaluation: 'Fifteen objectives. Visible evidence. Honest results.',
};

export const eyebrows = {
  Overview: 'Advisor desk', Clients: 'Portfolio', Inbox: 'Human in the loop', Renewals: 'Retention',
  Outbox: 'Simulated dispatch', 'Data & quality': 'Governance', Evaluation: 'Evidence',
};

export const sectionIcons = {
  Overview: LayoutDashboard, Clients: Users, Inbox, Renewals: CalendarClock,
  Outbox: Send, 'Data & quality': ShieldCheck, Evaluation: ClipboardCheck,
};
