<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.18.0-Zürich" hasScaleBasedVisibilityFlag="0" minScale="1e+8" maxScale="0" styleCategories="AllStyleCategories">
  <flags>
    <Identifiable>1</Identifiable>
    <Removable>1</Removable>
    <Searchable>1</Searchable>
    <Private>0</Private>
  </flags>
  <temporal fetchMode="0" mode="0" enabled="0">
    <fixedRange>
      <start></start>
      <end></end>
    </fixedRange>
  </temporal>
  <customproperties>
    <property value="false" key="WMSBackgroundLayer"/>
    <property value="false" key="WMSPublishDataSourceUrl"/>
    <property value="0" key="embeddedWidgets/count"/>
    <property value="Value" key="identify/format"/>
  </customproperties>
  <pipe>
    <provider>
      <resampling zoomedOutResamplingMethod="nearestNeighbour" maxOversampling="2" zoomedInResamplingMethod="nearestNeighbour" enabled="false"/>
    </provider>
    <rasterrenderer nodataColor="" classificationMax="11" opacity="1" type="singlebandpseudocolor" alphaBand="-1" band="1" classificationMin="0">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>None</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Estimated</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader minimumValue="0" labelPrecision="0" clip="0" colorRampType="DISCRETE" maximumValue="11" classificationMode="1">
          <colorramp name="[source]" type="gradient">
            <Option type="Map">
              <Option name="color1" value="210,180,140,255" type="QString"/>
              <Option name="color2" value="255,165,0,255" type="QString"/>
              <Option name="discrete" value="0" type="QString"/>
              <Option name="rampType" value="gradient" type="QString"/>
              <Option name="stops" value="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255" type="QString"/>
            </Option>
            <prop k="color1" v="210,180,140,255"/>
            <prop k="color2" v="255,165,0,255"/>
            <prop k="discrete" v="0"/>
            <prop k="rampType" v="gradient"/>
            <prop k="stops" v="0.0909091;0,0,0,255:0.181818;124,79,0,255:0.272727;124,252,0,255:0.363636;255,0,0,255:0.454545;228,249,154,255:0.545455;211,211,211,255:0.636364;255,215,0,255:0.818182;255,0,255,255:0.909091;60,179,113,255"/>
          </colorramp>
          <item value="0" label="&lt;= 0" color="#d2b48c" alpha="255"/>
          <item value="10" label="ALGAE" color="#0091ff" alpha="255"/>
          <item value="11" label="MAERL" color="#757472" alpha="255"/>
          <item value="12" label="URCHIN" color="#ff0000" alpha="255"/>
          <item value="13" label="BEACHCAST" color="#e67b09" alpha="255"/>
          <item value="14" label="ANGIO" color="#2da12b" alpha="255"/>
          <item value="15" label="WOOD" color="#a1952b" alpha="255"/>
          <item value="16" label="GRASS" color="#c1f507" alpha="255"/>
          <item value="17" label="ROCK" color="#b5b5b3" alpha="255"/>
          <item value="18" label="SEDIMENT" color="#ffff00" alpha="255"/>
          <item value="19" label="ANTHRO" color="#000000" alpha="255"/>
          <item value="1010" label="BROWN" color="#6e5400" alpha="255"/>
          <item value="1011" label="GREEN" color="#19b01b" alpha="255"/>
          <item value="1013" label="TURF" color="#9e219a" alpha="255"/>
          <item value="1110" label="MAERL" color="#757472" alpha="255"/>
          <item value="1210" label="URCHIN" color="#ff0000" alpha="255"/>
          <item value="1310" label="BEACHCAST_BROWN" color="#e67b09" alpha="255"/>
          <item value="1311" label="BEACHCAST_ANGIO" color="#03fcba" alpha="255"/>
          <item value="1410" label="ANGIO" color="#2da12b" alpha="255"/>
          <item value="1510" label="WOOD" color="#a1952b" alpha="255"/>
          <item value="1610" label="GRASS" color="#c1f507" alpha="255"/>
          <item value="1710" label="BOULDER" color="#b5b5b3" alpha="255"/>
          <item value="1711" label="COBBLE" color="#b5b5b3" alpha="255"/>
          <item value="1712" label="GRAVEL" color="#b5b5b3" alpha="255"/>
          <item value="1810" label="SAND" color="#ffff00" alpha="255"/>
          <item value="1811" label="MUD" color="#ffb700" alpha="255"/>
          <item value="1910" label="ANTHRO" color="#000000" alpha="255"/>
          <item value="101011" label="CHOFI" color="#C7D58E" alpha="255"/>
          <item value="101013" label="LAMHY" color="#C17094" alpha="255"/>
          <item value="101015" label="PELCA" color="#5EB9D3" alpha="255"/>
          <item value="101016" label="SACLA" color="#638A9C" alpha="255"/>
          <item value="101017" label="FUCSE" color="#638A9C" alpha="255"/>
          <item value="101018" label="ASCNO" color="#6A4735" alpha="255"/>
          <item value="101020" label="FUCVE" color="#C224CC" alpha="255"/>
          <item value="101310" label="TURF" color="#9e219a" alpha="255"/>
          <item value="131010" label="BEACHCAST_BROWN" color="#e67b09" alpha="255"/>
          <item value="141010" label="ZOSMA" color="#6F9536" alpha="255"/>
          <item value="151010" label="WOOD" color="#a1952b" alpha="255"/>
          <item value="161010" label="GRASS" color="#c1f507" alpha="255"/>
          <item value="171010" label="BOULDER" color="#b5b5b3" alpha="255"/>
          <item value="171012" label="BOULDER_LAV" color="#7791C4" alpha="255"/>
          <item value="171112" label="COBBLE" color="#b5b5b3" alpha="255"/>
          <item value="171210" label="GRAVEL" color="#b5b5b3" alpha="255"/>
          <item value="181010" label="SAND" color="#ffff00" alpha="255"/>
          <item value="191010" label="ANTHRO" color="#000000" alpha="255"/>
          <rampLegendSettings prefix="" suffix="" maximumLabel="" minimumLabel="" orientation="2" direction="0">
            <numericFormat id="basic">
              <Option type="Map">
                <Option name="decimal_separator" value="" type="QChar"/>
                <Option name="decimals" value="6" type="int"/>
                <Option name="rounding_type" value="0" type="int"/>
                <Option name="show_plus" value="false" type="bool"/>
                <Option name="show_thousand_separator" value="true" type="bool"/>
                <Option name="show_trailing_zeros" value="false" type="bool"/>
                <Option name="thousand_separator" value="" type="QChar"/>
              </Option>
            </numericFormat>
          </rampLegendSettings>
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
    <brightnesscontrast brightness="0" gamma="1" contrast="0"/>
    <huesaturation saturation="0" colorizeOn="0" colorizeRed="255" colorizeGreen="128" colorizeBlue="128" grayscaleMode="0" colorizeStrength="100"/>
    <rasterresampler maxOversampling="2"/>
    <resamplingStage>resamplingFilter</resamplingStage>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
