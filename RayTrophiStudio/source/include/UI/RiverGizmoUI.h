#pragma once
struct UIContext;
// Water V4 rivers in the viewport: the line, banks, points and falls of every
// river, picked and dragged by hand. The selection lives in
// Water::waterEditState(), every change goes through rtapi::waterRiverEdit, so
// the panel and water.river_edit see and do the same thing.
//   click a point / the line   select
//   drag the arrows            move (Ctrl: 0.5 m steps)
//   drag a bank square         width
//   Ctrl+click the line        insert a point there
//   Delete                     remove the point
//   Draw Points (panel)        click the ground to extend the river, Esc ends
namespace RiverGizmoUI {
void drawViewport(UIContext& ctx, bool orthographic, bool showGizmos, bool& hit);
}
