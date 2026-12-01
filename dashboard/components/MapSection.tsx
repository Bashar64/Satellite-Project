"use client";

import dynamic from "next/dynamic";
import type { TourStop } from "@/lib/data";

// MapLibre needs the browser, so the map is only rendered on the client
const DamageMap = dynamic(() => import("./DamageMap"), {
  ssr: false,
  loading: () => <div className="h-[60vh] min-h-[360px] w-full border border-rule bg-wash md:h-[620px]" />,
});

export default function MapSection({ stops }: { stops: TourStop[] }) {
  return <DamageMap stops={stops} />;
}
